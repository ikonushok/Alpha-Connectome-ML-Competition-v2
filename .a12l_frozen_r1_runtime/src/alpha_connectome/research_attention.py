"""F07 fixed sliding-window attention: design/P0 only, not a registered fit ID.

SPEC is the canonical recipe, fixed before any data access. The coordinator must
bind it, the source/test SHA, shared trainer/scaler and memberships before fit.
No CLI, data access or experiment-artifact creation occurs in this module.

Training: forward_chunk returns every supplied row and None; prepend up to 255
real scaled rows, recompute with current weights, and apply loss only to NEW rows.
Inference: forward_stream carries bounded K/V with fixed weights; pass None at
each sequence start. Process warmup and unscored rows exactly like other rows.
make_predictor snapshots weights and resets K/V for each full-sequence call.
The caller owns Fit-only X0 scaling, masking, output clipping and Global WP.

One block is essential: cached keys/values depend only on their own input row.
A second block would expand the input receptive field beyond 255 past rows.
No positional encoding: history is a content-addressed set within the window;
this recipe does not distinguish the order of past rows inside that window.
This is a research Torch backend, not a C++ production runtime or release claim.
"""

from __future__ import annotations

from copy import deepcopy
from typing import NamedTuple

import torch  # Before any possible PyArrow import on this Windows runtime.
import numpy as np
from torch import nn

from .features import FEATURE_NAMES, TARGET_NAMES

INPUT_SIZE = len(FEATURE_NAMES)
WIDTH = 128
HEADS = 4
HEAD_DIM = WIDTH // HEADS
WINDOW = 256
CONTEXT_STEPS = WINDOW - 1
QUERY_CHUNK_STEPS = 256
PARAMETER_COUNT = 114306
PARITY_ATOL = 2e-5
PARITY_RTOL = 2e-4
PARAMETER_NAMES = tuple(
    f"{layer}.{part}"
    for layer in ("input", "norm1", "query", "key", "value", "attention_out",
                  "norm2", "ff_in", "ff_out", "head")
    for part in ("weight", "bias")
)

SPEC = {
    "recipe_id": "F07-ATTN128-W256-v1",
    "status": "design_and_synthetic_only; coordinator binding required before fit",
    "family": "F07 causal self-attention",
    "representation": "X0; shared Fit-only feature mean/std; canonical 112 order",
    "target_order": list(TARGET_NAMES),
    "architecture": {
        "input_projection": [112, 128], "blocks": 1, "width": 128,
        "heads": 4, "head_dim": 32, "window_including_current": 256,
        "context_steps": 255, "attention_scale": "1/sqrt(32)",
        "order": "z=input(x); a=z+O(attend(Q(LN1(z)),K(LN1(z)),V(LN1(z)))); "
                 "h=a+FFout(ReLU(FFin(LN2(a)))); p=head(h)",
        "layer_norm": "rowwise 128 channels, affine, eps=1e-5; no final LN",
        "feedforward": [128, 128, 128], "head": [128, 2],
        "all_linear_biases": True, "dropout": 0.0,
        "position_encoding": "none; no absolute position or relative-lag bias",
        "attention_mask": "0 <= query_position-key_position < 256; no padding keys",
        "parameter_count": PARAMETER_COUNT,
    },
    "initialization": {
        "seed": 17, "device": "cpu", "dtype": "float32",
        "rng": "private torch.Generator; ambient CPU RNG restored",
        "parameter_order": list(PARAMETER_NAMES),
        "draw_order": ["input.weight", "query.weight", "key.weight", "value.weight",
                       "attention_out.weight", "ff_in.weight", "ff_out.weight", "head.weight"],
        "weights": "Xavier uniform gain=1 except ff_in: Kaiming uniform fan_in ReLU",
        "biases": "all zero", "layer_norm_weight": "ones; no RNG draws",
    },
    "training": {
        "stage": "P1", "epochs": 3, "checkpoint_epochs": [1, 3],
        "selection": "highest Tune mean Global WP; earliest epoch on exact tie",
        "batch_sequences": 8, "chunk_steps": 256, "sequence_steps": 20000,
        "warmup_steps": 99, "seed": 17, "representation": "X0",
        "history": "prepend min(start,255) real rows with current weights; state=None",
        "loss": "shared weighted_mse on new masked rows only; raw outputs, "
                "clipped targets, per-target Fit-global weight means",
        "optimizer": "AdamW", "learning_rate": 0.001, "betas": [0.9, 0.999],
        "epsilon": 1e-8, "weight_decay": 1e-4,
        "decay_parameters": "ndim >= 2 only; no bias or LayerNorm decay",
        "amsgrad": False, "foreach": False, "fused": False,
        "scheduler": "none", "gradient_accumulation": 1,
        "gradient_norm_clip": 1.0, "gradient_norm_type": 2.0,
        "optimizer_state": "zero, no resume", "dtype": "float32",
        "amp": False, "tf32": False, "deterministic_algorithms": True,
        "cudnn_benchmark": False,
        "epoch_order": "shared research_neural.epoch_order; seed17, whole sequences",
        "error_policy": "fail on nonfinite or nondeterminism; no hidden recipe changes",
    },
    "inference": {
        "backend": "Torch float32 explicit matmul/softmax; fixed weight snapshot",
        "query_chunk_steps": QUERY_CHUNK_STEPS,
        "state": "K and V [batch,4,<=255,32], actual rows only, oldest evicted",
        "reset": "each full-sequence callable starts empty; all rows update K/V",
        "outputs": "raw float32 [time,2]; shared evaluator clips and scores",
        "parity_atol": PARITY_ATOL, "parity_rtol": PARITY_RTOL,
        "cache_bytes_per_sequence": 2 * HEADS * CONTEXT_STEPS * HEAD_DIM * 4,
    },
    "controls": {
        "W1-GRU": {"parameters": 59266, "history": "recurrent; not bounded to 255"},
        "W1-TCN": {"parameters": 164802, "history": "252 past rows"},
        "W1-MLP": {"parameters": 31234, "history": "current row only"},
        "comparison": "same memberships/scaler/mask/metric; three epochs are neither "
                      "equal compute nor equal convergence; Compare remains development",
    },
    "cost": {
        "linear_macs_per_row": 112 * 128 + 6 * 128 * 128 + 128 * 2,
        "attention_useful_macs_per_row_at_full_window": 2 * 256 * 128,
        "implementation": "dense masked query blocks: at most 256 queries x 511 keys; "
                          "masked pairs still incur matmul cost, not sparse attention",
        "training_overhead": "up to 255 rows recomputed per 256 new rows plus backward",
        "excluded_from_macs": "bias, LayerNorm, softmax, ReLU, copying, scoring and I/O",
        "runtime": "unmeasured on real data/GPU; record wall/CPU/VRAM/RAM before comparison",
    },
    "limitations": ["no history beyond lag255", "no lag/order encoding within past window",
                    "no capacity/compute matched control", "no CUDA or trained-weight parity yet",
                    "not integrated into shared recipe validation; no actual fit/quality evidence"],
}


class KVState(NamedTuple):
    keys: torch.Tensor
    values: torch.Tensor


class ResearchAttention(nn.Module):
    """One pre-LN block with an exact sliding input receptive field of 256."""

    context_steps = CONTEXT_STEPS
    receptive_field = WINDOW

    def __init__(self, seed: int = 17) -> None:
        super().__init__()
        options = {"device": "cpu", "dtype": torch.float32}
        with torch.random.fork_rng(devices=[]):
            self.input = nn.Linear(INPUT_SIZE, WIDTH, **options)
            self.norm1 = nn.LayerNorm(WIDTH, eps=1e-5, **options)
            self.query = nn.Linear(WIDTH, WIDTH, **options)
            self.key = nn.Linear(WIDTH, WIDTH, **options)
            self.value = nn.Linear(WIDTH, WIDTH, **options)
            self.attention_out = nn.Linear(WIDTH, WIDTH, **options)
            self.norm2 = nn.LayerNorm(WIDTH, eps=1e-5, **options)
            self.ff_in = nn.Linear(WIDTH, WIDTH, **options)
            self.ff_out = nn.Linear(WIDTH, WIDTH, **options)
            self.head = nn.Linear(WIDTH, len(TARGET_NAMES), **options)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        for layer in (self.input, self.query, self.key, self.value,
                      self.attention_out, self.ff_in, self.ff_out, self.head):
            if layer is self.ff_in:
                nn.init.kaiming_uniform_(layer.weight, mode="fan_in", nonlinearity="relu",
                                        generator=generator)
            else:
                nn.init.xavier_uniform_(layer.weight, gain=1, generator=generator)
            nn.init.zeros_(layer.bias)
        for layer in (self.norm1, self.norm2):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)

    def initial_state(self, batch: int, device=None) -> None:
        """Training recomputes raw history; it must never carry stale K/V."""
        if batch < 1:
            raise ValueError("batch must be positive")
        return None

    def _check_input(self, x: torch.Tensor) -> None:
        if x.ndim != 3 or x.shape[0] < 1 or x.shape[2] != INPUT_SIZE:
            raise ValueError("expected [positive batch, time, 112]")
        if x.dtype != torch.float32 or any(p.dtype != torch.float32 for p in self.parameters()):
            raise TypeError("F07 requires float32 inputs and parameters")
        if x.device != self.head.weight.device:
            raise ValueError("input and model must share device")
        if torch.is_autocast_enabled(x.device.type):
            raise TypeError("F07 requires autocast disabled")

    def _project(self, x):
        z = self.input(x)
        norm = self.norm1(z)
        q, k, v = (layer(norm).reshape(x.shape[0], x.shape[1], HEADS, HEAD_DIM)
                   .transpose(1, 2) for layer in (self.query, self.key, self.value))
        return z, q, k, v

    def _attend(self, q, k, v, prefix: int):
        # Split queries for bounded memory, not the available causal history.
        parts = []
        for start in range(0, q.shape[2], QUERY_CHUNK_STEPS):
            stop = min(start + QUERY_CHUNK_STEPS, q.shape[2])
            left = max(0, prefix + start - CONTEXT_STEPS)
            right = prefix + stop
            query_positions = torch.arange(prefix + start, right, device=q.device)
            key_positions = torch.arange(left, right, device=q.device)
            lag = query_positions[:, None] - key_positions[None, :]
            allowed = (lag >= 0) & (lag < WINDOW)
            scores = (q[:, :, start:stop] @ k[:, :, left:right].transpose(-2, -1))
            scores = scores * (HEAD_DIM ** -0.5)
            weights = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
            parts.append(weights @ v[:, :, left:right])
        return torch.cat(parts, dim=2).transpose(1, 2).contiguous().flatten(2)

    def _finish(self, z, attended):
        hidden = z + self.attention_out(attended)
        hidden = hidden + self.ff_out(torch.relu(self.ff_in(self.norm2(hidden))))
        return self.head(hidden)

    def forward_chunk(self, x: torch.Tensor, state=None):
        self._check_input(x)
        if state is not None:
            raise ValueError("training requires state=None and recomputed 255-row context")
        if x.shape[1] == 0:
            return x.new_empty((x.shape[0], 0, len(TARGET_NAMES))), None
        z, q, k, v = self._project(x)
        return self._finish(z, self._attend(q, k, v, prefix=0)), None

    def forward(self, x: torch.Tensor):
        return self.forward_chunk(x)[0]

    def _check_state(self, x, state):
        if not isinstance(state, KVState):
            raise TypeError("stream state must be KVState")
        expected = (x.shape[0], HEADS)
        for value in state:
            if (value.ndim != 4 or value.shape[:2] != expected
                    or value.shape[2] > CONTEXT_STEPS or value.shape[3] != HEAD_DIM):
                raise ValueError("K/V must be [batch,4,<=255,32]")
            if value.dtype != torch.float32 or value.device != x.device:
                raise ValueError("K/V dtype/device must match float32 input")
        if state.keys.shape != state.values.shape:
            raise ValueError("K/V shapes must match")

    @torch.no_grad()
    def forward_stream(self, x: torch.Tensor, state: KVState | None = None):
        """Inference only. Fixed weights, all rows, None at each sequence start."""
        self._check_input(x)
        if state is None:
            shape = (x.shape[0], HEADS, 0, HEAD_DIM)
            state = KVState(x.new_empty(shape), x.new_empty(shape))
        self._check_state(x, state)
        if x.shape[1] == 0:
            return x.new_empty((x.shape[0], 0, len(TARGET_NAMES))), state
        z, q, k, v = self._project(x)
        prefix = state.keys.shape[2]
        k = torch.cat((state.keys, k), dim=2)
        v = torch.cat((state.values, v), dim=2)
        output = self._finish(z, self._attend(q, k, v, prefix))
        # Own just the bounded history; do not retain full-chunk storage or graphs.
        next_state = KVState(k[:, :, -CONTEXT_STEPS:].clone(),
                             v[:, :, -CONTEXT_STEPS:].clone())
        return output, next_state


def build_model(seed: int = 17) -> ResearchAttention:
    return ResearchAttention(seed)


class AttentionPredictor:
    """Research-only predictor with a private frozen checkpoint snapshot."""

    def __init__(self, model: ResearchAttention, device=None):
        if not isinstance(model, ResearchAttention):
            raise TypeError("expected the fixed F07 ResearchAttention")
        self._model = deepcopy(model).eval()
        if device is not None:
            self._model.to(device=device)
        self._model.requires_grad_(False)
        if any(p.dtype != torch.float32 for p in self._model.parameters()):
            raise TypeError("F07 predictor requires float32 weights")
        if not all(torch.isfinite(p).all().item() for p in self._model.parameters()):
            raise ValueError("F07 predictor weights must be finite")
        self.provenance = {
            "recipe_id": SPEC["recipe_id"], "backend": "torch_float32_window_attention",
            "device": str(self._model.head.weight.device), "window": WINDOW,
            "parameter_count": PARAMETER_COUNT, "checkpoint_snapshot": True,
            "parity_atol": PARITY_ATOL, "parity_rtol": PARITY_RTOL,
        }

    @staticmethod
    def _input(x):
        values = np.asarray(x)
        if values.ndim != 2 or values.shape[1] != INPUT_SIZE:
            raise ValueError("expected scaled X0 [time,112]")
        if values.dtype != np.float32:
            raise TypeError("F07 predictor requires float32 input")
        if not np.isfinite(values).all():
            raise ValueError("F07 predictor input must be finite")
        return values

    def forward_chunk(self, x: np.ndarray, state: KVState | None = None):
        values = self._input(x)
        with torch.inference_mode():
            # Copy also supports read-only store arrays and non-contiguous slices.
            tensor = torch.tensor(values, device=self._model.head.weight.device).unsqueeze(0)
            output, state = self._model.forward_stream(tensor, state)
            prediction = output[0].cpu().numpy()
        if not np.isfinite(prediction).all():
            raise FloatingPointError("F07 prediction contains NaN or Inf")
        return prediction, state

    def __call__(self, x: np.ndarray) -> np.ndarray:
        values = self._input(x)
        result = np.empty((len(values), len(TARGET_NAMES)), dtype=np.float32)
        state = None
        for start in range(0, len(values), QUERY_CHUNK_STEPS):
            stop = min(start + QUERY_CHUNK_STEPS, len(values))
            result[start:stop], state = self.forward_chunk(values[start:stop], state)
        return result


def make_predictor(model: ResearchAttention, device=None) -> AttentionPredictor:
    """No data, scoring or GPU choice implicit in factory; device defaults to model."""
    return AttentionPredictor(model, device)
