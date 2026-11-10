"""F11-GROUPS: fixed rowwise grouping hypothesis, pending coordinator binding.

One shared encoder maps each canonical 52-field i0/i1 block to 64 ReLU
activations. The ordered concatenation [encoder(i0), encoder(i1), a] enters
a 136 -> 128 ReLU -> 2 head. This is neither a graph nor a physical model.
Sharing the encoder does not make the ordered head invariant to swapping i0/i1;
the common X0 scaler also has separate Fit statistics for each input feature.

Generic neural API: build_model(seed=17), initial_state(batch, device) -> None,
forward_chunk(float32[B,T,112], None) -> (raw float32[B,T,2], None), and
make_predictor(model, device)(scaled float32[T,112]) -> raw float32[T,2].
context_steps=0: no temporal memory or recomputation. Every row is processed,
including warmup and unscored rows. Scaling, masking, loss, clipping, metric,
Tune selection and protocol binding belong to the existing common pipeline.

The MLP's generic rowwise predictor is reused without changing its module.
Bind this file, features.py, research_mlp.py, research_neural.py and the shared
data/scorer sources before a real fit. The current train_neural allowlist/CLI
does not admit this recipe; the coordinator must integrate it after P1. There
is no fit CLI here. Imports/build/predict never read datasets or choose CUDA.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from .features import FEATURE_NAMES, TARGET_NAMES
from .research_mlp import make_predictor as _make_rowwise_predictor


GROUP_NAMES = tuple(
    tuple(name for name in FEATURE_NAMES if name.startswith(prefix))
    for prefix in ("i0_", "i1_", "a")
)
# Derive slices from the sole canonical order; fail closed if that contract moves.
if (
    tuple(map(len, GROUP_NAMES)) != (52, 52, 8)
    or sum(GROUP_NAMES, ()) != FEATURE_NAMES
    or tuple(name[3:] for name in GROUP_NAMES[0])
    != tuple(name[3:] for name in GROUP_NAMES[1])
):
    raise RuntimeError("F11 requires aligned canonical i0/i1/a groups of 52/52/8")
I0_SLICE = slice(0, len(GROUP_NAMES[0]))
I1_SLICE = slice(I0_SLICE.stop, I0_SLICE.stop + len(GROUP_NAMES[1]))
A_SLICE = slice(I1_SLICE.stop, len(FEATURE_NAMES))

# This is the pre-data recipe, not evidence of protocol binding or a fitted model.
SPEC = {
    "recipe_id": "F11-GROUPS",
    "version": 1,
    "status": "fixed design; pending coordinator protocol binding and fit admission",
    "family": "F11 group encoder; no graph topology or physics constraints",
    "stage": "P1",
    "representation": "X0",
    "scaler": "shared Fit-only per-feature X0 mean/std; no group refit or tying",
    "feature_names": FEATURE_NAMES,
    "group_names": GROUP_NAMES,
    "target_names": TARGET_NAMES,
    "encoder": {"dimensions": [52, 64], "activation": "ReLU", "shared": True},
    "concatenation": ["encoder(i0)", "encoder(i1)", "a8 unchanged"],
    "head_dimensions": [136, 128, 2],
    "hidden_activation": "ReLU",
    "output_activation": "identity; raw outputs, shared scorer owns clipping",
    "bias": True,
    "normalization": "none after shared X0 scaling",
    "dropout": 0.0,
    "temporal_state": "none; initial_state and returned state are None",
    "context_steps": 0,
    "initialization": {
        "seed": 17,
        "device": "CPU",
        "rng": "new private CPU torch.Generator; preserve global CPU RNG",
        "order": ["encoder.weight", "hidden.weight", "head.weight"],
        "hidden_weights": "Kaiming uniform, a=0, mode=fan_in, nonlinearity=relu",
        "head_weight": "Xavier uniform, gain=1",
        "biases": "zero after initializing each layer weight; no RNG draw",
    },
    "training": {
        "implementation": "research_neural; coordinator integration required",
        "seed": 17,
        "dtype": "float32",
        "device": "CUDA only after coordinator resource preflight; no fallback",
        "mixed_precision": False,
        "tf32": False,
        "deterministic_algorithms": True,
        "cudnn_benchmark": False,
        "epochs": 3,
        "checkpoint_epochs": [1, 3],
        "selection": "max Tune global mean WP; tie -> earliest epoch",
        "batch_sequences": 8,
        "sequence_steps": 20_000,
        "warmup_steps": 99,
        "chunk_steps": 256,
        "last_chunk_steps": 32,
        "epoch_order": "research_neural.epoch_order(ids, epoch, seed=17)",
        "loss": "sum_mask,t(abs(clip(y_t,-2,2))/Fit_weight_mean_t * "
                "(raw_prediction_t-clip(y_t,-2,2))**2) / (2 * scored_rows)",
        "optimizer": "AdamW",
        "learning_rate": 0.001,
        "betas": [0.9, 0.999],
        "epsilon": 1e-8,
        "weight_decay": 0.0001,
        "decay_parameters": "ndim >= 2 only; no bias decay",
        "amsgrad": False,
        "foreach": False,
        "fused": False,
        "scheduler": "none; constant learning rate",
        "gradient_accumulation": 1,
        "gradient_norm_clip": 1.0,
        "gradient_norm_type": 2.0,
        "optimizer_state": "zero initialization; no checkpoint resume",
        "updates": "once per chunk with nonempty scored mask; skip empty chunks",
        "nonfinite_policy": "fail; no automatic changes to recipe",
    },
    "evaluation": "eval/inference_mode; fixed weights; all rows; 256-row chunks; "
                  "shared float32 clipped Global WP and original scored mask",
    "compare_gate": "coordinator locks choices and binds memberships/scaler/source "
                    "SHA before Compare; no Compare access in this module",
    "control": "W1-MLP on identical memberships, X0 scaler, masks and training recipe",
    "parameters": 21_186,
    "control_parameters": 31_234,
    "parameter_difference": -10_048,
    "limitations": [
        "grouping, weight sharing and smaller capacity change together",
        "ordered head is not swap invariant; no target-swap law is assumed",
        "encoder sharing is on scaled coordinates; raw feature scales differ",
        "no temporal state; not the unimplemented grouped GRU proposal",
        "no graph edges, topology, physical limits or causal mechanism claims",
        "single seed/recipe; no conclusion about the entire F11 family",
    ],
}


class ResearchGroups(nn.Module):
    context_steps = 0

    def __init__(self, seed: int = 17) -> None:
        super().__init__()
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.random.fork_rng(devices=[]):
            self.encoder = nn.Linear(52, 64, device="cpu", dtype=torch.float32)
            self.hidden = nn.Linear(136, 128, device="cpu", dtype=torch.float32)
            self.head = nn.Linear(128, len(TARGET_NAMES), device="cpu", dtype=torch.float32)
            for layer in (self.encoder, self.hidden):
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
            raise ValueError("F11-GROUPS has no temporal state")
        if x.ndim != 3 or x.shape[-1] != len(FEATURE_NAMES):
            raise ValueError("F11-GROUPS inputs must have shape [batch, time, 112]")
        if x.dtype != torch.float32:
            raise ValueError("F11-GROUPS inputs must be float32")
        h0 = torch.relu(self.encoder(x[..., I0_SLICE]))
        h1 = torch.relu(self.encoder(x[..., I1_SLICE]))
        combined = torch.cat((h0, h1, x[..., A_SLICE]), dim=-1)
        return self.head(torch.relu(self.hidden(combined))), None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_chunk(x)[0]


def build_model(seed: int = 17) -> ResearchGroups:
    """Build on CPU; seed 17 is the only admitted seed in SPEC."""
    return ResearchGroups(seed=seed)


def make_predictor(
    model: ResearchGroups, device: torch.device | str,
) -> Callable[[np.ndarray], np.ndarray]:
    """Reuse the existing stateless predictor through the forward_chunk API.

    The caller owns X0 scaling and model placement. The callable holds this
    model, restores its train/eval mode, and must not overlap optimizer updates.
    Every invocation is independent; it returns all rows, without clipping.
    """
    return _make_rowwise_predictor(model, device)
