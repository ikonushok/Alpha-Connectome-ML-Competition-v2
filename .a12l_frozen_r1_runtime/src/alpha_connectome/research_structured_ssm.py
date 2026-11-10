"""R4 S4D-Lin on X0: complex diagonal modes with ZOH and stateful FFT tiles.

Mathematics: Gu et al., https://arxiv.org/abs/2206.11893 (S4D-Lin).
Reference architecture: https://github.com/state-spaces/s4/blob/main/models/s4/s4d.py
This implementation adds explicit chunk carry to the S4D convolution. It does
not import the earlier scalar DSSM, train, read data, or claim native readiness.
"""

from __future__ import annotations

from collections.abc import Callable
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .features import FEATURE_NAMES, TARGET_NAMES

INPUT_SIZE = len(FEATURE_NAMES)
CHANNELS = 64
MODES = 16
BLOCKS = 2
CHUNK_STEPS = 256
PARAMETER_COUNT = 32706
PARITY_ATOL = 5e-5
PARITY_RTOL = 5e-4

# Canonical scientific recipe. The coordinator binds SPEC, source, initialization,
# environment, memberships and scaler hashes in the common frozen R4 protocol.
SPEC = {
    "recipe_id": "R4-S4D-LIN-X0",
    "version": 1,
    "family": "S4D-Lin, ZOH discretization, conjugate-pair complex diagonal SSM",
    "sources": ["https://arxiv.org/abs/2206.11893",
                "https://github.com/state-spaces/s4/blob/main/models/s4/s4d.py"],
    "difference_from_W2_DSSM": "16 complex oscillatory modes/channel with learned continuous-time poles, dt and C; earlier DSSM has one bounded real exponential/channel",
    "input": "X0 canonical112, common frozen Fit512-only mean/std scaler",
    "dimensions": {"input": 112, "channels": 64, "complex_modes": 16,
                   "real_state_dimension_per_channel": 32, "blocks": 2, "output": 2},
    "parameter_count": PARAMETER_COUNT,
    "state": {"shape": "[2,batch,64,16]", "dtype": "complex64",
              "bytes_per_sequence": 16384, "initial": "zero; reset per seq_ix"},
    "dtype": "every parameter/input/output float32; derived spectral values and state complex64; no AMP/TF32/autocast",
    "equations_in_order": [
        "z0 = Linear112x64(x)",
        "per block: u = LayerNorm(z, eps=1e-5), channel axis only",
        "A = -exp(log_A_real) + i*A_imag; dt=exp(log_dt); B=1 fixed",
        "a=exp(dt*A); b=expm1(dt*A)/A (zero-order hold)",
        "h[t]=a*h[t-1]+b*u[t]; v[t]=2*Re(sum_n C*h[t])+D*u[t]",
        "z_next=z+GLU(Linear64x128(GELU(v, approximate='none')))",
        "raw_prediction=Linear64x2(z2), ordered t0,t1; no output clipping",
    ],
    "initialization": {
        "seed": 17, "rng": "private CPU torch.Generator; ambient RNG preserved",
        "order": "input Xavier; each block: log_dt uniform, C normal, D normal, mixing Xavier; head Xavier",
        "log_dt": "uniform(log(.001),log(.1)), independent per channel",
        "log_A_real": "log(.5) per channel/mode; trainable",
        "A_imag": "pi*n, n=0..15 per channel; trainable",
        "C": "real/imag independent N(0,1/2), stored float32 [64,16,2]",
        "D": "N(0,1)", "linear_weights": "Xavier uniform gain=1",
        "linear_biases": "zero", "LayerNorm": "weight=1,bias=0",
    },
    "scan": {
        "method": "causal zero-padded real FFT convolution plus analytic incoming-state response",
        "kernel": "k[j]=2*Re(sum_n C*b*exp(dt*A*j))",
        "carry_output": "2*Re(sum_n C*exp(dt*A*(t+1))*h_before)",
        "carry_state": "exp(dt*A*L)*h_before + b*sum_t exp(dt*A*(L-1-t))*u[t]",
        "tile_steps": CHUNK_STEPS, "row": "direct same discrete recurrence for L=1",
        "work": "per block O(H*N*L+B*H*N*L+B*H*L*log(L)); no inverse decay powers",
        "storage": "spectral basis O(H*N*L), not O(B*H*N*L); no state truncation at tiles",
    },
    "training": {
        "seed": 17, "epochs": 10, "checkpoint_epochs": [1, 3, 6, 10],
        "batch_sequences": 8, "chunk_steps": 256, "context_steps": 0,
        "sequence_steps": 20000, "last_chunk_steps": 32,
        "tbptt": "detach state after each training chunk; preserve values across optimizer steps",
        "order": "shared research_neural.epoch_order, pilot_wave1_v1/epoch namespace",
        "optimizer": "shared AdamW lr=.001 betas=(.9,.999) eps=1e-8 amsgrad/foreach/fused=False",
        "weight_decay": "1e-4 for ndim>=2 (linear weights and C); other tensors zero; A components stored flat to exclude poles from decay",
        "scheduler": "none", "gradient_clip": "global L2 norm 1; accumulation=1",
        "loss": "shared weighted_mse: mean scored rows/targets abs(clip(y,-2,2))/Fit_weight_mean * (raw_p-clip(y,-2,2))^2",
        "empty_mask": "advance state, skip optimizer including decay",
        "checkpoint_choice": "highest Tune Global WP of 1/3/6/10; exact tie earlier; lock all R4 selections before Compare",
        "failure": "nonfinite loss/gradient/prediction/state or failed parity stops recipe; no retuning",
    },
    "evaluation": "shared scorer and Fit-only scaler; fixed weights; every row including warmup/unscored; fresh state per sequence",
    "controls": "same P2 Fit512/Tune128/Compare256; weighted GRU and fixed 50/50 LightGBM/model against LightGBM/GRU; Compare is development",
    "parity": {"atol": PARITY_ATOL, "rtol": PARITY_RTOL,
               "gradient_atol": 5e-5, "gradient_rtol": 5e-4},
    "admission": "real fit only after common R4 freeze/review and coordinator resource allocation; Confirm768/valid/ZIP/platform closed",
    "limitations": "one seed and size; S4D-Lin variant, not low-rank S4 or selective Mamba; no matched-capacity causal claim; TBPTT256 gradient horizon; no native runtime claim",
}


def _linear(inputs: int, outputs: int) -> nn.Linear:
    return nn.Linear(inputs, outputs, device="cpu", dtype=torch.float32)


class _S4DBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(CHANNELS, eps=1e-5, device="cpu", dtype=torch.float32)
        self.log_dt = nn.Parameter(torch.zeros(CHANNELS, dtype=torch.float32))
        # Flat spectral parameters follow the existing optimizer's no-decay rule.
        self.log_A_real = nn.Parameter(torch.full((CHANNELS * MODES,), math.log(.5), dtype=torch.float32))
        self.A_imag = nn.Parameter((math.pi * torch.arange(MODES, dtype=torch.float32)).repeat(CHANNELS))
        self.C = nn.Parameter(torch.zeros(CHANNELS, MODES, 2, dtype=torch.float32))
        self.D = nn.Parameter(torch.zeros(CHANNELS, dtype=torch.float32))
        self.mix = _linear(CHANNELS, 2 * CHANNELS)

    def coefficients(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        A = torch.complex(-self.log_A_real.exp(), self.A_imag).reshape(CHANNELS, MODES)
        dtA = self.log_dt.exp()[:, None] * A
        return dtA, torch.expm1(dtA) / A, torch.view_as_complex(self.C)

    def forward(self, z: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = self.norm(z).transpose(1, 2)  # B,H,L; norm never spans time.
        length = u.shape[-1]
        dtA, b, C = self.coefficients()
        if length == 1:
            next_state = dtA.exp() * state + b * u[..., 0, None]
            v = (2 * (C * next_state).sum(dim=-1).real).unsqueeze(-1)
        else:
            times = torch.arange(length + 1, dtype=torch.float32, device=z.device)
            basis = torch.exp(dtA[..., None] * times)
            kernel = 2 * torch.einsum("hn,hnt->ht", C * b, basis[..., :length]).real
            fft_length = 1 << (2 * length - 1).bit_length()
            v = torch.fft.irfft(torch.fft.rfft(u, n=fft_length)
                               * torch.fft.rfft(kernel, n=fft_length), n=fft_length)[..., :length]
            v = v + 2 * torch.einsum("bhn,hnt->bht", state * C, basis[..., 1:]).real
            next_state = (basis[..., -1] * state
                          + b * torch.einsum("bht,hnt->bhn", u.to(torch.complex64),
                                             basis[..., :length].flip(-1)))
        v = (v + self.D[None, :, None] * u).transpose(1, 2)
        return z + F.glu(self.mix(F.gelu(v, approximate="none")), dim=-1), next_state


class StructuredS4D(nn.Module):
    """Fixed R4 model; parameter tensors float32, recurrence state complex64."""

    context_steps = 0
    input_size = INPUT_SIZE

    def __init__(self, seed: int = 17) -> None:
        super().__init__()
        self.initialization_seed = seed
        with torch.random.fork_rng(devices=[]):
            self.input = _linear(INPUT_SIZE, CHANNELS)
            self.blocks = nn.ModuleList(_S4DBlock() for _ in range(BLOCKS))
            self.head = _linear(CHANNELS, len(TARGET_NAMES))
        generator = torch.Generator(device="cpu").manual_seed(seed)

        def initialize_linear(layer: nn.Linear) -> None:
            nn.init.xavier_uniform_(layer.weight, gain=1., generator=generator)
            nn.init.zeros_(layer.bias)

        initialize_linear(self.input)
        for block in self.blocks:
            nn.init.uniform_(block.log_dt, math.log(.001), math.log(.1), generator=generator)
            nn.init.normal_(block.C, std=math.sqrt(.5), generator=generator)
            nn.init.normal_(block.D, generator=generator)
            initialize_linear(block.mix)
        initialize_linear(self.head)

    def initial_state(self, batch: int, device: str | torch.device | None = None) -> torch.Tensor:
        return torch.zeros((BLOCKS, batch, CHANNELS, MODES), dtype=torch.complex64,
                           device=self.head.weight.device if device is None else device)

    def _check(self, x: torch.Tensor, state: torch.Tensor | None) -> torch.Tensor:
        if x.ndim != 3 or x.shape[0] < 1 or x.shape[2] != INPUT_SIZE:
            raise ValueError("expected [positive batch,time,112] X0")
        if x.dtype != torch.float32 or any(p.dtype != torch.float32 for p in self.parameters()):
            raise TypeError("S4D requires float32 inputs and parameters")
        if torch.is_autocast_enabled(x.device.type):
            raise TypeError("S4D requires autocast disabled")
        if x.device != self.head.weight.device:
            raise ValueError("model and input must share device")
        if state is None:
            state = self.initial_state(x.shape[0], x.device)
        if state.shape != (BLOCKS, x.shape[0], CHANNELS, MODES):
            raise ValueError("state must be [2,batch,64,16]")
        if state.dtype != torch.complex64 or state.device != x.device:
            raise ValueError("state must be complex64 on input device")
        return state

    def _tile(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.input(x)
        carried = []
        for block, previous in zip(self.blocks, state, strict=True):
            z, following = block(z, previous)
            carried.append(following)
        return self.head(z), torch.stack(carried)

    def forward_chunk(self, x: torch.Tensor, state: torch.Tensor | None = None
                      ) -> tuple[torch.Tensor, torch.Tensor]:
        """Carry every row through <=256-row tiles; only trainer detaches state."""
        state = self._check(x, state)
        if not x.shape[1]:
            return x.new_empty((x.shape[0], 0, len(TARGET_NAMES))), state.clone()
        pieces = []
        for start in range(0, x.shape[1], CHUNK_STEPS):
            output, state = self._tile(x[:, start:start + CHUNK_STEPS], state)
            pieces.append(output)
        return torch.cat(pieces, dim=1), state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_chunk(x)[0]


def build_model(seed: int = 17) -> StructuredS4D:
    return StructuredS4D(seed)


def make_predictor(model: StructuredS4D, device: str | torch.device | None = None
                   ) -> Callable[[np.ndarray], np.ndarray]:
    """Research evaluator: caller scales X0, resets each sequence, no clipping."""
    actual_device = model.head.weight.device
    if device is not None:
        requested = torch.device(device)
        if requested.type != actual_device.type or (requested.index is not None and requested.index != actual_device.index):
            raise ValueError("place model on requested device before make_predictor")

    def predict_sequence(x: np.ndarray) -> np.ndarray:
        values = np.asarray(x)
        if values.ndim != 2 or values.shape[1] != INPUT_SIZE or values.dtype != np.float32:
            raise ValueError("expected float32 scaled [time,112] X0")
        if not np.isfinite(values).all():
            raise ValueError("S4D inputs must be finite")
        result = np.empty((len(values), len(TARGET_NAMES)), dtype=np.float32)
        was_training = model.training
        model.eval()
        state = None
        try:
            with torch.inference_mode():
                for start in range(0, len(values), CHUNK_STEPS):
                    chunk = torch.tensor(values[start:start + CHUNK_STEPS],
                                         device=model.head.weight.device).unsqueeze(0)
                    prediction, state = model.forward_chunk(chunk, state)
                    if not torch.isfinite(state).all():
                        raise FloatingPointError("nonfinite S4D state")
                    result[start:start + CHUNK_STEPS] = prediction[0].cpu().numpy()
            if not np.isfinite(result).all():
                raise FloatingPointError("nonfinite S4D predictions")
            return result
        finally:
            model.train(was_training)

    return predict_sequence


@torch.no_grad()
def check_synthetic_parity(model: StructuredS4D, steps: int = 20000) -> dict:
    """Initial/selected weights on their actual device; no data or file access.

    Explicit row calls exercise the recurrent L=1 branch, and irregular chunks
    exercise FFT carry. A changed future checks prefix causality. No tolerance,
    weight, RNG or thread-setting changes; caller persists/hashes the receipt.
    """
    if steps < 257:
        raise ValueError("parity requires at least 257 rows")
    rng = np.random.default_rng(104729)
    values = rng.normal(size=(steps, INPUT_SIZE)).astype(np.float32)
    values[::257] *= np.float32(10)
    values[steps // 2:steps // 2 + 99] = 0
    x = torch.tensor(values[None], device=model.head.weight.device)
    full, full_state = model.forward_chunk(x)
    row_parts, row_state = [], None
    for index in range(steps):
        part, row_state = model.forward_chunk(x[:, index:index + 1], row_state)
        row_parts.append(part)
    row = torch.cat(row_parts, dim=1)
    cuts = sorted({0, 1, 98, 99, 100, 255, 256, 257, steps // 2, steps})
    parts, state = [], None
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        part, state = model.forward_chunk(x[:, lo:hi], state)
        parts.append(part)
    chunked = torch.cat(parts, dim=1)
    errors = {}
    for name, reference, actual in (
        ("row_output", full, row), ("row_state", full_state, row_state),
        ("chunk_output", full, chunked), ("chunk_state", full_state, state),
    ):
        torch.testing.assert_close(actual, reference, atol=PARITY_ATOL, rtol=PARITY_RTOL)
        errors[name + "_max_abs_error"] = float((actual - reference).abs().max())
    changed = x[:, :257].clone()
    changed[:, 99:] = -3 * changed[:, 99:] + 2
    causal, _ = model.forward_chunk(changed)
    torch.testing.assert_close(causal[:, :99], full[:, :99], atol=PARITY_ATOL, rtol=PARITY_RTOL)
    errors["future_prefix_max_abs_error"] = float((causal[:, :99] - full[:, :99]).abs().max())
    predictor = make_predictor(model)
    predicted = predictor(values)
    np.testing.assert_allclose(predicted, full[0].cpu().numpy(), atol=PARITY_ATOL, rtol=PARITY_RTOL)
    predictor(values[steps // 2:steps // 2 + 257])
    np.testing.assert_array_equal(predictor(values), predicted)
    np.testing.assert_allclose(predictor(values[:99]), predicted[:99], atol=PARITY_ATOL, rtol=PARITY_RTOL)
    return {
        "kind": "synthetic_S4D_Lin_FFT_vs_row_and_chunk_carry", "steps": steps,
        "device": str(x.device), "parameter_dtype": "float32", "state_dtype": "complex64",
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "atol": PARITY_ATOL, "rtol": PARITY_RTOL, **errors,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "reset_exact": True, "causality_prefix_steps": 99,
        "scope": "synthetic forward/state/row/chunk/reset/causality only; no data quality or production-runtime claim",
    }
