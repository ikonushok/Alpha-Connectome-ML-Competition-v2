"""R4 positive-candidate minGRU; research backend, not a production GRU core.

Recurrence follows Were RNNs All We Needed?, arXiv:2410.01201v3, Appendix B.
The affine scan evaluates that recurrence directly in float32: no inverse
products or long cumulative-log subtraction. No data I/O or fit on import.
The shared trainer owns scaling, weighted loss, TBPTT detach and checkpoints.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .features import FEATURE_NAMES, TARGET_NAMES

INPUT_SIZE = len(FEATURE_NAMES)
HIDDEN_SIZE = 128
NUM_LAYERS = 2
SCAN_STEPS = 256
PARAMETER_COUNT = 62210
PARITY_ATOL = 2e-5
PARITY_RTOL = 2e-4

# Canonical architecture/initialization metadata for the coordinator's freeze.
# This is one recipe, not a configurable hyperparameter search.
SPEC = {
    "recipe_id": "R4-MINGRU", "version": 1,
    "paper": "https://arxiv.org/html/2410.01201v3#A2",
    "family": "minGRU with positive candidate g, Appendix B recurrence",
    "model_module": "alpha_connectome.research_mingru",
    "model_class": "ResearchMinGRU", "representation": "X0", "context_steps": 0,
    "dimensions": {"input": 112, "hidden": 128, "layers": 2, "output": 2},
    "parameter_count": PARAMETER_COUNT,
    "equations": [
        "u_0[t] = scaled_X0[t]",
        "z_l[t] = sigmoid(Wz_l u_l[t] + bz_l)",
        "c_l[t] = g(Wh_l u_l[t] + bh_l), g(v)=v+0.5 if v>=0 else sigmoid(v)",
        "h_l[t] = (1-z_l[t])*h_l[t-1] + z_l[t]*c_l[t]; u_(l+1)[t]=h_l[t]",
        "raw_prediction[t] = Whead h_1[t] + bhead; target order t0,t1",
    ],
    "state": "zero [2,batch,128] per sequence; no learned initial state",
    "other_layers": "no normalization, residual, dropout, output activation or clipping",
    "dtype": "float32 parameters/inputs/scan/state/output; no AMP or TF32",
    "initialization": {
        "device": "cpu", "seed": 17,
        "rng": "private CPU torch.Generator.manual_seed(seed); ambient RNG restored",
        "weight_order": ["layers.0.gate", "layers.0.candidate", "layers.1.gate",
                         "layers.1.candidate", "head"],
        "weights": "Xavier uniform gain=1 in listed order", "biases": "zero",
    },
    "scan": {
        "method": "inclusive affine doubling of (a,b)=(1-z,z*g(candidate))",
        "composition": "(a_right*a_left, b_right+a_right*b_left)",
        "tile_steps": SCAN_STEPS, "stages_per_256_tile": 8,
        "carry": "final state into next tile, no detach inside model",
        "numeric": "bounded decay products; no cumsum division or log cancellation",
    },
    "training": {
        "seed": 17, "epochs": 10, "checkpoint_epochs": [1, 3, 6, 10],
        "batch_sequences": 8, "chunk_steps": 256, "last_chunk_steps": 32,
        "optimizer": "AdamW", "learning_rate": 0.001, "betas": [0.9, 0.999],
        "epsilon": 1e-8, "weight_decay": 0.0001,
        "decay_parameters": "ndim>=2 only; no bias decay",
        "amsgrad": False, "foreach": False, "fused": False,
        "scheduler": "none", "gradient_accumulation": 1, "gradient_norm_clip": 1.0,
        "gradient_norm_type": 2.0,
        "loss": "shared weighted_mse; abs(clipped target)/Fit mean; raw outputs",
        "tbptt": "shared trainer detaches state each chunk, retains values",
        "mask": "all rows update state; skip optimizer for empty scored mask",
        "checkpoint": "highest Tune mean Global WP; earliest epoch on exact tie",
    },
    "controls": ["P2 GRU2x64 seed17", "fixed 50/50 minGRU + P2 LightGBM vs P2 LGB/GRU"],
    "split": "frozen research_wave2_split.json Fit512/Tune128/Compare256; Confirm768 closed",
    "evaluation": "shared scaler/scorer; fresh state; Compare after all checkpoint selections",
    "parity": {"atol": PARITY_ATOL, "rtol": PARITY_RTOL,
               "gradient_atol": PARITY_ATOL, "gradient_rtol": PARITY_RTOL},
    "cost": {"dense_macs_per_row": 61696, "state_float32_per_sequence": 256,
             "scan_work": "O(B*T*H*log(256)) per layer, bounded tiles",
             "wall_time": "requires allocated-device preflight; not measured on real data"},
    "admission": "coordinator freezes protocol/source/init/scaler SHA and assigns resources before fit",
    "limitations": "research Torch evaluator; no production/native runtime claim; one seed; TBPTT256",
}


def _positive_candidate(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x >= 0, x + 0.5, torch.sigmoid(x))


def _affine_scan(a: torch.Tensor, b: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    """Inclusive associative composition, O(log T) dispatches, no in-place ops.

    A prefix represents h -> a*h+b. Right composed with left is
    (a_right*a_left, b_right+a_right*b_left). At each doubling, old prefixes
    are read together, so no future row can enter an earlier output.
    """
    distance = 1
    while distance < a.shape[1]:
        b = torch.cat((b[:, :distance],
                       b[:, distance:] + a[:, distance:] * b[:, :-distance]), dim=1)
        a = torch.cat((a[:, :distance], a[:, distance:] * a[:, :-distance]), dim=1)
        distance *= 2
    return b + a * state.unsqueeze(1)


def _serial_scan(a: torch.Tensor, b: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    """Independent short autograd oracle; never used by training/prediction."""
    outputs = []
    for at, bt in zip(a.unbind(1), b.unbind(1), strict=True):
        state = at * state + bt
        outputs.append(state)
    return torch.stack(outputs, dim=1)


class _MinGRULayer(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.gate = nn.Linear(input_size, HIDDEN_SIZE, device="cpu", dtype=torch.float32)
        self.candidate = nn.Linear(input_size, HIDDEN_SIZE, device="cpu", dtype=torch.float32)

    def forward(self, x: torch.Tensor, state: torch.Tensor, scan=_affine_scan):
        z = torch.sigmoid(self.gate(x))
        h = scan(1.0 - z, z * _positive_candidate(self.candidate(x)), state)
        return h, h[:, -1].clone()


class ResearchMinGRU(nn.Module):
    """Fixed minGRU2x128; accepts scaled canonical X0, never masks or targets."""

    context_steps = 0
    input_size = INPUT_SIZE

    def __init__(self, seed: int = 17) -> None:
        super().__init__()
        self.initialization_seed = seed
        with torch.random.fork_rng(devices=[]):
            self.layers = nn.ModuleList([_MinGRULayer(INPUT_SIZE), _MinGRULayer(HIDDEN_SIZE)])
            self.head = nn.Linear(HIDDEN_SIZE, len(TARGET_NAMES), device="cpu", dtype=torch.float32)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        for linear in (self.layers[0].gate, self.layers[0].candidate,
                       self.layers[1].gate, self.layers[1].candidate, self.head):
            nn.init.xavier_uniform_(linear.weight, gain=1.0, generator=generator)
            nn.init.zeros_(linear.bias)

    def initial_state(self, batch: int, device=None) -> torch.Tensor:
        if batch <= 0:
            raise ValueError("batch must be positive")
        return torch.zeros(NUM_LAYERS, batch, HIDDEN_SIZE, dtype=torch.float32,
                           device=self.head.weight.device if device is None else device)

    def _tile(self, x, state, scan=_affine_scan):
        carried = []
        for layer, previous in zip(self.layers, state, strict=True):
            x, next_state = layer(x, previous, scan)
            carried.append(next_state)
        return self.head(x), torch.stack(carried)

    def forward_chunk(self, x: torch.Tensor, state=None):
        if x.ndim != 3 or x.shape[0] < 1 or x.shape[2] != INPUT_SIZE or x.dtype != torch.float32:
            raise ValueError("x must be float32 [positive batch,time,112]")
        if self.head.weight.dtype != torch.float32 or x.device != self.head.weight.device:
            raise ValueError("model and inputs must share float32 dtype/device")
        if state is None:
            state = self.initial_state(x.shape[0], x.device)
        if state.shape != (NUM_LAYERS, x.shape[0], HIDDEN_SIZE):
            raise ValueError("state must have shape [2,batch,128]")
        if state.dtype != torch.float32 or state.device != x.device:
            raise ValueError("state must share input float32 dtype/device")
        if x.shape[1] == 0:
            return x.new_empty((x.shape[0], 0, len(TARGET_NAMES))), state.clone()
        outputs = []
        for start in range(0, x.shape[1], SCAN_STEPS):
            result, state = self._tile(x[:, start:start + SCAN_STEPS], state)
            outputs.append(result)
        return torch.cat(outputs, dim=1), state

    def forward(self, x: torch.Tensor, state=None):
        return self.forward_chunk(x, state)


def build_model(seed: int = 17) -> ResearchMinGRU:
    return ResearchMinGRU(seed)


def make_predictor(model: ResearchMinGRU, device=None):
    """Snapshot fixed weights; fresh state per numpy sequence; research only.

    Does not move or change mode/weights of the trainer's model. No input
    scaling or output clipping: both remain shared-stage responsibilities.
    """
    requested = model.head.weight.device if device is None else torch.device(device)
    frozen = copy.deepcopy(model).to(requested).eval()

    def predict(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != INPUT_SIZE or x.dtype != np.float32:
            raise ValueError("predictor requires scaled float32 [time,112]")
        if not np.isfinite(x).all():
            raise FloatingPointError("nonfinite minGRU inputs")
        with torch.inference_mode():
            output, _ = frozen.forward_chunk(torch.tensor(x, device=requested).unsqueeze(0))
            result = output[0].cpu().numpy().copy()
        if not np.isfinite(result).all():
            raise FloatingPointError("nonfinite minGRU outputs")
        return result

    return predict


def _numpy_serial_reference(model: ResearchMinGRU, x: np.ndarray):
    """QA only: independent NumPy equations, sequential hidden state updates."""
    def sigmoid(v):
        e = np.exp(-np.abs(v))
        return np.where(v >= 0, 1.0 / (1.0 + e), e / (1.0 + e))

    def linear(layer, value):
        return value @ layer.weight.detach().cpu().numpy().T + layer.bias.detach().cpu().numpy()

    states = []
    for layer in model.layers:
        z = sigmoid(linear(layer.gate, x))
        raw = linear(layer.candidate, x)
        candidate = np.where(raw >= 0, raw + np.float32(0.5), sigmoid(raw))
        state = np.zeros(HIDDEN_SIZE, dtype=np.float32)
        output = np.empty((len(x), HIDDEN_SIZE), dtype=np.float32)
        for t in range(len(x)):
            state = (np.float32(1.0) - z[t]) * state + z[t] * candidate[t]
            output[t] = state
        states.append(state)
        x = output
    return linear(model.head, x), np.stack(states)[:, None, :]


@torch.no_grad()
def check_synthetic_parity(model: ResearchMinGRU, steps: int = 20000) -> dict:
    """One fixed synthetic sequence; run again on the selected checkpoint.

    Full and irregular chunks run on the model's actual device. Row calls use
    a CPU snapshot to avoid 20k Python CUDA dispatches in this QA routine.
    Neither RNG, thread settings, model mode nor weights are changed.
    """
    if steps < 257:
        raise ValueError("parity requires at least 257 steps")
    started = time.perf_counter()
    rng = np.random.default_rng(104729)
    x = rng.normal(0, 1, (steps, INPUT_SIZE)).astype(np.float32)
    x[::257] *= np.float32(16.0)
    x[99:103] = 0.0
    device = model.head.weight.device
    tx = torch.from_numpy(x[None]).to(device)
    errors = {}

    def compare(name, actual, expected):
        actual = actual.detach().cpu().numpy() if isinstance(actual, torch.Tensor) else actual
        expected = expected.detach().cpu().numpy() if isinstance(expected, torch.Tensor) else expected
        np.testing.assert_allclose(actual, expected, atol=PARITY_ATOL, rtol=PARITY_RTOL)
        errors[name] = float(np.max(np.abs(actual - expected), initial=0))

    full, full_state = model.forward_chunk(tx)
    reference, reference_state = _numpy_serial_reference(model, x)
    compare("numpy_serial_output", full[0], reference)
    compare("numpy_serial_state", full_state, reference_state)
    boundaries = [0, 99, *range(256, steps, 256), steps]
    chunks, state = [], None
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        output, state = model.forward_chunk(tx[:, lo:hi], state)
        chunks.append(output)
    compare("chunk_output", torch.cat(chunks, dim=1), full)
    compare("chunk_state", state, full_state)
    cpu = copy.deepcopy(model).cpu().eval()
    rows, state = [], None
    for row in torch.from_numpy(x[None]).split(1, dim=1):
        output, state = cpu.forward_chunk(row, state)
        rows.append(output)
    compare("row_output", torch.cat(rows, dim=1), full)
    compare("row_state", state, full_state)
    predict = make_predictor(model, device)
    compare("predictor", predict(x), full[0])
    predict(x[::-1].copy())  # a different sequence must not contaminate reset
    compare("reset", predict(x), full[0])
    prefix, prefix_state = model.forward_chunk(tx[:, :99])
    suffix, suffix_state = model.forward_chunk(tx[:, 99:], prefix_state)
    compare("warmup_prefix", prefix, full[:, :99])
    compare("warmup_continuation", suffix, full[:, 99:])
    compare("warmup_state", suffix_state, full_state)
    perturbed = tx.clone()
    perturbed[:, 257:] = -3.0 * perturbed[:, 257:] + 7.0
    causal, _ = model.forward_chunk(perturbed)
    compare("future_perturbation", causal[:, :257], full[:, :257])
    from .research_neural import state_sha256
    return {
        "kind": "synthetic_minGRU_full_chunk_row_numpy_state_reset_causality",
        "status": "pass", "steps": steps, "atol": PARITY_ATOL, "rtol": PARITY_RTOL,
        "max_abs_errors": errors, "wall_seconds": time.perf_counter() - started,
        "model_device": str(device), "row_device": "cpu", "dtype": "float32",
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "state_sha256": state_sha256(model),
        "scope": "synthetic weights supplied by caller; no real-data or production claim",
    }
