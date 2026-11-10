"""Fixed gated diagonal state-space research prototype; see SPEC below.

This is an original small supervised recurrence, NOT a reproduction of Mamba
or S4, and NOT the probabilistic/EM/filtering experiment proposed for F08.
Import/construction never reads data or trains. There is deliberately no fit CLI:
the coordinator must bind this recipe/code to the shared protocol before fit.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from .features import FEATURE_NAMES, TARGET_NAMES

# Written before implementation or data evaluation. This is the canonical recipe;
# a protocol binding must hash both this specification and its source file.
SPEC = {
    "recipe_id": "W2-DSSM",
    "version": 1,
    "family": "F06 gated diagonal state-space prototype; does not test F08",
    "controls": ["W1-GRU", "W1-R1"],
    "comparison": "same P1 memberships, X0 scaler and scorer; parameter counts differ",
    "input": "canonical raw112 through the shared Fit-only X0 mean/std scaler",
    "scale": "one global model; no scale labels, classifier, specialists or seq_ix input",
    "dtype": "float32 throughout; no AMP, TF32, float64 scan or autocast",
    "dimensions": {"input": 112, "channels": 64, "blocks": 2, "output": 2},
    "state": "one scalar per channel per block: [2,batch,64], 128 scalars/sequence",
    "equations_in_order": [
        "z0[t] = W_in x[t] + b_in",
        "for l=0,1: a_l = 0.95 + 0.049 * sigmoid(theta_l)",
        "u_l[t] = tanh(W_u_l z_l[t] + b_u_l)",
        "g_l[t] = sigmoid(W_g_l z_l[t] + b_g_l)",
        "h_l[t] = a_l * h_l[t-1] + (1-a_l) * u_l[t]",
        "z_(l+1)[t] = z_l[t] + W_o_l (g_l[t] * h_l[t]) + b_o_l",
        "p[t] = W_head z2[t] + b_head; output order t0,t1; no output clipping",
    ],
    "decay": "trainable, input-independent, bounded [0.95,0.999] in float32",
    "initialization": {
        "seed": 17,
        "rng": "private CPU torch.Generator, ambient CPU/CUDA RNG unchanged",
        "weight_order": ["input", "block0.drive", "block0.gate", "block0.output",
                         "block1.drive", "block1.gate", "block1.output", "head"],
        "weights": "Xavier uniform gain=1 in the listed order",
        "biases": "all zero",
        "theta": "logit((j+0.5)/64), j=0..63, identical in both blocks",
    },
    "other_layers": "no normalization, dropout, extra activations or learned initial state",
    "causality": "every row in order, including warmup 0..98 and unscored rows; reset per seq_ix",
    "scan": {
        "method": "inclusive doubling scan of (1-a)*u using powers a^(1,2,4,...)",
        "initial_state": "add a^(t+1)*h_before to inclusive scan",
        "max_tile_steps": 256,
        "reason": "distributivity gives the same recurrence in real arithmetic; no inverse powers or division by a^t; only bounded positive decay powers",
        "long_sequence": "carry final state across tiles, no truncation/reset at tile boundary",
        "rounding": "float32 addition order differs; outputs/states and gradients require parity checks",
    },
    "training": {
        "epochs": 3, "checkpoint_epochs": [1, 3], "batch_sequences": 8,
        "chunk_steps": 256, "context_steps": 0, "seed": 17,
        "sequence_steps": 20000, "last_chunk_steps": 32,
        "tbptt": "detach state after each training chunk, retain values across optimizer steps",
        "order": "reuse common epoch_order with seed17 and pilot_wave1_v1/epoch namespace",
        "optimizer": "AdamW lr=.001, betas=(.9,.999), eps=1e-8, amsgrad/foreach/fused=False",
        "weight_decay": "1e-4 only for tensors ndim>=2; theta and biases have no decay",
        "scheduler": "none", "gradient_clip": "global L2 norm 1; accumulation=1",
        "loss": "mean over 2 targets and scored rows of abs(clip(y,-2,2))/Fit_weight_mean * (raw_p-clip(y,-2,2))^2",
        "empty_mask": "advance state, skip optimizer including weight decay",
        "checkpoint_choice": "highest Tune mean Global WP among epochs1,3; exact tie -> earlier epoch; lock before Compare",
        "failure": "nonfinite loss/gradient/prediction or parity failure stops recipe; no hidden retuning",
    },
    "evaluation": "shared global WP with float32/clipping/weight/mask contract; full sequence with fixed weights, reset each call",
    "parity": {"atol": 2e-5, "rtol": 2e-4, "gradient_atol": 2e-5, "gradient_rtol": 2e-4},
    "admission": "design only: coordinator must bind SPEC, source/runtime/scaler/membership hashes and admit resource use before real fit",
    "limitations": "not a Mamba/S4/F08 result; no matched-parameter comparison; TBPTT256 limits gradient horizon, not state history; no production/native runtime claim",
}

INPUT_SIZE = len(FEATURE_NAMES)
CHANNELS = 64
BLOCKS = 2
CHUNK_STEPS = 256
PARAMETER_COUNT = 32450
PARITY_ATOL = SPEC["parity"]["atol"]
PARITY_RTOL = SPEC["parity"]["rtol"]


def _diagonal_scan(drive: torch.Tensor, decay: torch.Tensor,
                   state: torch.Tensor) -> torch.Tensor:
    """Inclusive affine scan, bounded tiles; caller validates shapes/dtype.

    At distance d the prefix contains the last d drives. Adding a**d times
    the preceding prefix doubles that covered range, including at the left
    edge. All powers are <=1; unlike inverse-power cumsum this does not amplify
    early values exponentially. This establishes real-arithmetic equivalence;
    float32 and autograd parity are separate measured contracts.
    """
    values = (1.0 - decay) * drive
    distance = 1
    power = decay
    while distance < drive.shape[1]:
        values = torch.cat((values[:, :distance],
                            values[:, distance:] + power * values[:, :-distance]), dim=1)
        distance *= 2
        power = power * power
    exponents = torch.arange(1, drive.shape[1] + 1, device=drive.device,
                             dtype=torch.float32).unsqueeze(-1)
    return values + decay.pow(exponents).unsqueeze(0) * state.unsqueeze(1)


def _serial_reference(drive: torch.Tensor, decay: torch.Tensor,
                      state: torch.Tensor) -> torch.Tensor:
    """QA oracle only, never selected by a training/prediction backend flag."""
    values = []
    for row in drive.unbind(dim=1):
        state = decay * state + (1.0 - decay) * row
        values.append(state)
    return torch.stack(values, dim=1)


def _linear(inputs: int, outputs: int) -> nn.Linear:
    return nn.Linear(inputs, outputs, bias=True, device="cpu", dtype=torch.float32)


class _DiagonalBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.drive = _linear(CHANNELS, CHANNELS)
        self.gate = _linear(CHANNELS, CHANNELS)
        self.output = _linear(CHANNELS, CHANNELS)
        self.theta = nn.Parameter(torch.zeros(CHANNELS, dtype=torch.float32))

    def decay(self) -> torch.Tensor:
        return 0.95 + 0.049 * self.theta.sigmoid()

    def forward(self, z: torch.Tensor, state: torch.Tensor,
                scan: Callable = _diagonal_scan) -> tuple[torch.Tensor, torch.Tensor]:
        states = scan(self.drive(z).tanh(), self.decay(), state)
        result = z + self.output(self.gate(z).sigmoid() * states)
        return result, states[:, -1].clone()


class GatedDiagonalSSM(nn.Module):
    """Two causal diagonal blocks; no mask, targets or sequence keys accepted."""

    context_steps = 0
    input_size = INPUT_SIZE

    def __init__(self, seed: int = 17) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.input = _linear(INPUT_SIZE, CHANNELS)
            self.blocks = nn.ModuleList(_DiagonalBlock() for _ in range(BLOCKS))
            self.head = _linear(CHANNELS, len(TARGET_NAMES))
        generator = torch.Generator(device="cpu").manual_seed(seed)
        layers = [self.input]
        for block in self.blocks:
            layers.extend((block.drive, block.gate, block.output))
        layers.append(self.head)
        for layer in layers:
            nn.init.xavier_uniform_(layer.weight, gain=1.0, generator=generator)
            nn.init.zeros_(layer.bias)
        fractions = (torch.arange(CHANNELS, dtype=torch.float32) + 0.5) / CHANNELS
        with torch.no_grad():
            for block in self.blocks:
                block.theta.copy_(torch.logit(fractions))

    def initial_state(self, batch: int, device: str | torch.device | None = None
                      ) -> torch.Tensor:
        if not isinstance(batch, int) or isinstance(batch, bool) or batch < 1:
            raise ValueError("batch must be a positive integer")
        return torch.zeros((BLOCKS, batch, CHANNELS), dtype=torch.float32,
                           device=self.head.weight.device if device is None else device)

    def _check(self, x: torch.Tensor, state: torch.Tensor | None) -> torch.Tensor:
        if x.ndim != 3 or x.shape[0] < 1 or x.shape[2] != INPUT_SIZE:
            raise ValueError("expected [positive batch,time,112] input")
        if x.dtype != torch.float32 or any(p.dtype != torch.float32 for p in self.parameters()):
            raise TypeError("DSSM requires float32 inputs and parameters")
        if torch.is_autocast_enabled(x.device.type):
            raise TypeError("DSSM requires autocast disabled")
        if x.device != self.head.weight.device:
            raise ValueError("model and input must share a device")
        if state is None:
            state = self.initial_state(x.shape[0], x.device)
        if state.shape != (BLOCKS, x.shape[0], CHANNELS):
            raise ValueError("state must have shape [2,batch,64]")
        if state.dtype != torch.float32 or state.device != x.device:
            raise ValueError("state must share input dtype/device")
        return state

    def _tile(self, x: torch.Tensor, state: torch.Tensor,
              scan: Callable = _diagonal_scan) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.input(x)
        carried = []
        for block, previous in zip(self.blocks, state, strict=True):
            z, next_state = block(z, previous, scan)
            carried.append(next_state)
        return self.head(z), torch.stack(carried)

    def forward_chunk(self, x: torch.Tensor, state: torch.Tensor | None = None
                      ) -> tuple[torch.Tensor, torch.Tensor]:
        """Process every supplied row. Only the trainer detaches TBPTT state.

        Internal <=256 tiles bound numerical depth even for a full 20k call;
        they neither detach nor reset. Returned state owns bounded storage.
        """
        state = self._check(x, state)
        if x.shape[1] == 0:
            return x.new_empty((x.shape[0], 0, len(TARGET_NAMES))), state.clone()
        pieces = []
        for start in range(0, x.shape[1], CHUNK_STEPS):
            output, state = self._tile(x[:, start:start + CHUNK_STEPS], state)
            pieces.append(output)
        return torch.cat(pieces, dim=1), state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_chunk(x)[0]


def build_model(seed: int = 17) -> GatedDiagonalSSM:
    """Create the fixed recipe in CPU float32 without consuming ambient RNG."""
    return GatedDiagonalSSM(seed)


def make_predictor(model: GatedDiagonalSSM, device: str | torch.device | None = None
                   ) -> Callable[[np.ndarray], np.ndarray]:
    """Fixed weights, all rows, reset per call; no scaling/clipping/data reads.

    The caller places the model on the requested device. Refuse a mismatching
    request instead of moving a shared model. CPU is useful for synthetic QA;
    actual fit/evaluation device and selected-checkpoint parity are bound by the
    coordinator. This is a research evaluator, not a native submission runtime.
    """
    if device is not None:
        requested = torch.device(device)
        actual = model.head.weight.device
        if requested.type != actual.type or (requested.index is not None and requested.index != actual.index):
            raise ValueError("place the model on the requested device before make_predictor")
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise TypeError("DSSM inference requires float32 parameters")

    def predict_sequence(x: np.ndarray) -> np.ndarray:
        values = np.asarray(x)
        if values.ndim != 2 or values.shape[1] != INPUT_SIZE:
            raise ValueError("expected scaled [time,112] X0")
        if values.dtype != np.float32:
            raise TypeError("DSSM inference requires scaled float32 X0")
        if not np.isfinite(values).all():
            raise ValueError("DSSM inputs must be finite")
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
                    result[start:start + CHUNK_STEPS] = prediction[0].cpu().numpy()
            if not np.isfinite(result).all():
                raise FloatingPointError("DSSM predictions must be finite")
            return result
        finally:
            model.train(was_training)

    return predict_sequence


@torch.no_grad()
def check_synthetic_parity(model: GatedDiagonalSSM, steps: int = 20000) -> dict:
    """QA for initial/selected checkpoint on its actual device, no data I/O.

    Compare parallel scan to stepwise recurrence, then alternate chunk
    boundaries (including warmup row99) and the sequence-resetting predictor.
    No weight/RNG/thread mutation or tolerance adjustment. Evidence persistence
    and weight/source hashing belong to the caller's protocol binding.
    """
    if steps < 257:
        raise ValueError("parity requires at least 257 rows")
    rng = np.random.default_rng(104729)
    values = rng.normal(0, 1, (steps, INPUT_SIZE)).astype(np.float32)
    values[::257] *= np.float32(10)
    values[steps // 2:steps // 2 + 99] = 0
    x = torch.tensor(values[None], device=model.head.weight.device)
    actual, actual_state = model.forward_chunk(x)
    serial, serial_state = model._tile(x, model.initial_state(1), _serial_reference)
    torch.testing.assert_close(actual, serial, atol=PARITY_ATOL, rtol=PARITY_RTOL)
    torch.testing.assert_close(actual_state, serial_state, atol=PARITY_ATOL, rtol=PARITY_RTOL)
    cuts = sorted({0, 1, 98, 99, 100, 255, 256, 257, steps})
    pieces, state = [], None
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        part, state = model.forward_chunk(x[:, lo:hi], state)
        pieces.append(part)
    chunked = torch.cat(pieces, dim=1)
    torch.testing.assert_close(actual, chunked, atol=PARITY_ATOL, rtol=PARITY_RTOL)
    torch.testing.assert_close(actual_state, state, atol=PARITY_ATOL, rtol=PARITY_RTOL)
    predictor = make_predictor(model)
    predicted = predictor(values)
    np.testing.assert_allclose(predicted, actual[0].cpu().numpy(), atol=PARITY_ATOL, rtol=PARITY_RTOL)
    np.testing.assert_array_equal(predictor(values), predicted)
    np.testing.assert_allclose(predictor(values[:99]), predicted[:99], atol=PARITY_ATOL, rtol=PARITY_RTOL)
    return {
        "kind": "synthetic_only_diagonal_recurrence_parity", "steps": steps,
        "device": str(x.device), "dtype": str(x.dtype), "torch_version": str(torch.__version__),
        "numpy_version": np.__version__, "atol": PARITY_ATOL, "rtol": PARITY_RTOL,
        "output_max_abs_error": float((actual - serial).abs().max()),
        "state_max_abs_error": float((actual_state - serial_state).abs().max()),
        "chunked_output_max_abs_error": float((actual - chunked).abs().max()),
        "chunked_state_max_abs_error": float((actual_state - state).abs().max()),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "scope": "forward/state parity, full rows, warmup boundary, reset; no real-data quality or runtime claim",
    }
