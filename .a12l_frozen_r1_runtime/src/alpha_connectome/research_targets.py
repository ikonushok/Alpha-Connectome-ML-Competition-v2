"""A1: independent target GRUs with the shared two-output training objective.

Each backbone starts as a distinct copy of ResearchGRU(seed).gru; each scalar
head copies its target's row of the same reference head (including its Xavier
scale). The shared trainer owns loss, one optimizer, joint gradient clipping,
TBPTT detach and selection of one checkpoint for the pair.

Inference uses two instances of the existing C++ core, never a Python GRU
implementation. Factories and parity checks write no evidence: the P4 runner
owns receipts and the pre-evaluation parity gate. Native construction reads
and authenticates the existing DLL/build metadata, but never opens datasets.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import time

import numpy as np
import torch
from torch import nn

from .research_gru import (
    HIDDEN_SIZE, INPUT_SIZE, NUM_LAYERS, PARITY_ATOL, PARITY_RTOL,
    NativeGRUPredictor, ResearchGRU,
)
from .research_neural import state_sha256

PARAMETER_COUNT = 118402


class IndependentTargetsGRU(nn.Module):
    """Two disjoint parameter sets; outputs and state are ordered (t0, t1)."""

    context_steps = 0

    def __init__(self, seed: int = 17) -> None:
        super().__init__()
        self.initialization_seed = seed
        reference = ResearchGRU(seed)
        self.grus = nn.ModuleList(deepcopy(reference.gru) for _ in range(2))
        with torch.random.fork_rng(devices=[]):
            self.heads = nn.ModuleList(
                nn.Linear(HIDDEN_SIZE, 1, device="cpu", dtype=torch.float32)
                for _ in range(2)
            )
        with torch.no_grad():
            for target, head in enumerate(self.heads):
                head.weight.copy_(reference.head.weight[target:target + 1])
                head.bias.copy_(reference.head.bias[target:target + 1])

    def initial_state(self, batch: int, device=None):
        if type(batch) is not int or batch <= 0:
            raise ValueError("batch must be a positive integer")
        device = self.heads[0].weight.device if device is None else device
        return tuple(torch.zeros(NUM_LAYERS, batch, HIDDEN_SIZE,
                                 dtype=torch.float32, device=device) for _ in range(2))

    def forward_chunk(self, x: torch.Tensor, state=None):
        if x.ndim != 3 or x.shape[2] != INPUT_SIZE or x.dtype != torch.float32:
            raise ValueError("x must be float32 [batch, steps, 112]")
        if x.shape[0] <= 0:
            raise ValueError("batch must be positive")
        if state is None:
            state = self.initial_state(x.shape[0], x.device)
        if not isinstance(state, tuple) or len(state) != 2:
            raise ValueError("state must be a tuple of two target states")
        for item in state:
            if not isinstance(item, torch.Tensor) or item.shape != (NUM_LAYERS, x.shape[0], HIDDEN_SIZE):
                raise ValueError("each target state must have shape [2, batch, 64]")
            if item.dtype != torch.float32 or item.device != x.device:
                raise ValueError("state must have the same float32 dtype/device as x")
        if x.shape[1] == 0:
            return x.new_empty((x.shape[0], 0, 2)), state
        outputs, states = [], []
        for gru, head, carry in zip(self.grus, self.heads, state):
            hidden, carry = gru(x, carry)
            outputs.append(head(hidden))
            states.append(carry)
        return torch.cat(outputs, dim=-1), tuple(states)

    def forward(self, x: torch.Tensor, state=None):
        return self.forward_chunk(x, state)


def build_model(seed: int = 17) -> IndependentTargetsGRU:
    return IndependentTargetsGRU(seed)


def _export_target(model: IndependentTargetsGRU, target: int) -> ResearchGRU:
    """Populate the unchanged two-output ABI; unused output is exactly zero."""
    exported = ResearchGRU(model.initialization_seed)
    exported.gru.load_state_dict(model.grus[target].state_dict())
    with torch.no_grad():
        exported.head.weight.zero_()
        exported.head.bias.zero_()
        exported.head.weight[target:target + 1].copy_(model.heads[target].weight)
        exported.head.bias[target:target + 1].copy_(model.heads[target].bias)
    return exported.eval()


class NativeTargetsPredictor:
    """Immutable native snapshots; __call__ resets both sequence states.

    forward_chunk accepts/returns (h_t0, h_t1), each float32 [2,64]. Input
    states are never mutated, and both branches process every supplied row.
    """

    def __init__(self, model: IndependentTargetsGRU):
        if not isinstance(model, IndependentTargetsGRU):
            raise TypeError("native targets inference requires IndependentTargetsGRU")
        if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
            raise ValueError("native weights must be float32; no implicit dtype fallback")
        self._predictors = []
        try:
            for target in range(2):
                self._predictors.append(NativeGRUPredictor(_export_target(model, target)))
        except BaseException:
            self.close()
            raise
        branches = [deepcopy(predictor.provenance) for predictor in self._predictors]
        self.provenance = {
            "backend": "two instances of the existing C++ AVX2 CPU float32 GRU core",
            "target_order": ["t0", "t1"], "export_output_columns": [0, 1],
            "unused_export_head": "zero weights and bias",
            "model_state_sha256": state_sha256(model),
            "parameter_sha256": hashlib.sha256(
                ("t0:" + branches[0]["parameter_sha256"] + "\nt1:"
                 + branches[1]["parameter_sha256"]).encode("ascii")
            ).hexdigest(),
            "branches": branches,
            "parity_atol": PARITY_ATOL, "parity_rtol": PARITY_RTOL,
        }

    def close(self):
        for predictor in self._predictors:
            predictor.close()

    def forward_chunk(self, x: np.ndarray, state=None):
        if state is None:
            state = (None, None)
        elif not isinstance(state, tuple) or len(state) != 2 or any(item is None for item in state):
            raise ValueError("state must be a tuple of two target states")
        outputs, states = [], []
        for target, (predictor, carry) in enumerate(zip(self._predictors, state)):
            prediction, carry = predictor.forward_chunk(x, carry)
            outputs.append(prediction[:, target:target + 1])
            states.append(carry)
        return np.concatenate(outputs, axis=1), tuple(states)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward_chunk(x)[0]


def make_predictor(model: IndependentTargetsGRU, device=None) -> NativeTargetsPredictor:
    """Snapshot native weights without changing the model or writing receipts.

    device is accepted for runner compatibility; inference is always native CPU.
    The runner must check and record parity before evaluating this checkpoint.
    """
    return NativeTargetsPredictor(model)


def check_synthetic_parity(model: IndependentTargetsGRU, *, steps: int = 20000) -> dict:
    """Check the original scalar-head model against native exports, without writes.

    Fixed tolerances cover raw outputs and both hidden states on the model's
    actual device. Preserve all module training flags, parameters and RNG.
    """
    if type(steps) is not int or steps < 257:
        raise ValueError("parity requires at least 257 steps to cover warmup/chunking")
    predictor = make_predictor(model)
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        device = model.heads[0].weight.device
        rng = np.random.default_rng(104729)
        x = rng.normal(0.0, 1.0, (steps, INPUT_SIZE)).astype(np.float32)
        x[::257] *= np.float32(16.0)
        x[99:103] = 0.0
        boundaries = [0, 99, *range(256, steps, 256), steps]
        with torch.inference_mode():
            torch_x = torch.from_numpy(x[None]).to(device)
            reference, state = model.forward_chunk(torch_x)
            torch_parts, torch_carry = [], None
            for lo, hi in zip(boundaries[:-1], boundaries[1:]):
                part, torch_carry = model.forward_chunk(torch_x[:, lo:hi], torch_carry)
                torch_parts.append(part)
            torch_chunked = torch.cat(torch_parts, dim=1)[0].cpu().numpy()
            torch_chunked_state = tuple(item[:, 0].cpu().numpy() for item in torch_carry)
        reference = reference[0].cpu().numpy()
        reference_state = tuple(item[:, 0].cpu().numpy() for item in state)
        started = time.perf_counter()
        actual, actual_state = predictor.forward_chunk(x)
        native_seconds = time.perf_counter() - started
        np.testing.assert_allclose(actual, reference, atol=PARITY_ATOL, rtol=PARITY_RTOL)
        np.testing.assert_allclose(actual, torch_chunked, atol=PARITY_ATOL, rtol=PARITY_RTOL)
        for target in range(2):
            np.testing.assert_allclose(actual_state[target], reference_state[target],
                                       atol=PARITY_ATOL, rtol=PARITY_RTOL)
            np.testing.assert_allclose(actual_state[target], torch_chunked_state[target],
                                       atol=PARITY_ATOL, rtol=PARITY_RTOL)
        pieces, carry = [], None
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            part, carry = predictor.forward_chunk(x[lo:hi], carry)
            pieces.append(part)
        np.testing.assert_array_equal(np.concatenate(pieces), actual)
        for target in range(2):
            np.testing.assert_array_equal(carry[target], actual_state[target])
        np.testing.assert_array_equal(predictor(x[:257]), actual[:257])
        np.testing.assert_array_equal(predictor(x[:99]), actual[:99])
        # Each row must also use exactly the same native state transition.
        row_parts, carry = [], None
        for row in x[:257]:
            part, carry = predictor.forward_chunk(row[None], carry)
            row_parts.append(part)
        np.testing.assert_array_equal(np.concatenate(row_parts), actual[:257])
        _, prefix_state = predictor.forward_chunk(x[:257])
        for target in range(2):
            np.testing.assert_array_equal(carry[target], prefix_state[target])
        return {
            "kind": "synthetic_only_independent_targets_native_parity", "steps": steps,
            "atol": PARITY_ATOL, "rtol": PARITY_RTOL,
            "output_max_abs_error": float(np.max(np.abs(actual - reference))),
            "output_max_abs_error_by_target": np.max(np.abs(actual - reference), axis=0).tolist(),
            "state_max_abs_error": max(float(np.max(np.abs(a - b)))
                                        for a, b in zip(actual_state, reference_state)),
            "state_max_abs_error_by_target": [float(np.max(np.abs(a - b)))
                                               for a, b in zip(actual_state, reference_state)],
            "chunked_reference_max_abs_error": float(np.max(np.abs(actual - torch_chunked))),
            "chunked_state_max_abs_error": max(float(np.max(np.abs(a - b)))
                                                for a, b in zip(actual_state, torch_chunked_state)),
            "full_chunk_warmup_reset_causal": "pass", "row_prefix_steps": 257,
            "native_seconds": native_seconds,
            "timing_scope": "one synthetic sequence; excludes data/scaling/scoring I/O",
            "reference_device": str(device), "torch_version": str(torch.__version__),
            "numpy_version": np.__version__, "torch_num_threads": torch.get_num_threads(),
            "predictor_provenance": deepcopy(predictor.provenance),
        }
    finally:
        predictor.close()
        for module, was_training in modes:
            module.training = was_training
