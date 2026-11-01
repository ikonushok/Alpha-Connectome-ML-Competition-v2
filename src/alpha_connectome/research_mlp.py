"""W1-MLP: row-wise 112 -> 128 -> 128 -> 2, with the frozen initialization.

Coordinator entry point (after the shared store/preflight is ready)::

    store = ResearchStore(stage="P1")
    output_dir = bind_attempt("W1-MLP", [path_to_this_module, path_to_trainer])
    model = build_model(seed=17)
    train_neural(store, "W1-MLP", model, output_dir,
                 lambda fixed_model: make_predictor(fixed_model, "cuda"))

The predictor returns raw float32 outputs. Clipping belongs to the shared scorer.
The shared CLI is ``scripts/research_wave.py fit --recipe W1-MLP --attempt 1``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from .features import FEATURE_NAMES


class ResearchMLP(nn.Module):
    context_steps = 0

    def __init__(self, seed: int = 17) -> None:
        super().__init__()
        # Constructors consume the global CPU RNG; restore it after construction.
        # Every actual weight is initialized using this recipe's private generator.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.random.fork_rng(devices=[]):
            self.hidden1 = nn.Linear(len(FEATURE_NAMES), 128, device="cpu", dtype=torch.float32)
            self.hidden2 = nn.Linear(128, 128, device="cpu", dtype=torch.float32)
            self.head = nn.Linear(128, 2, device="cpu", dtype=torch.float32)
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
            raise ValueError("MLP has no temporal state")
        if x.ndim != 3 or x.shape[-1] != len(FEATURE_NAMES):
            raise ValueError("MLP inputs must have shape [batch, time, 112]")
        if x.dtype != torch.float32:
            raise ValueError("MLP inputs must be float32")
        hidden = torch.relu(self.hidden1(x))
        hidden = torch.relu(self.hidden2(hidden))
        return self.head(hidden), None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_chunk(x)[0]


def build_model(seed: int = 17) -> ResearchMLP:
    """Initialize on CPU with a private, reproducible seed; never select a device."""
    return ResearchMLP(seed=seed)


def make_predictor(
    model: ResearchMLP, device: torch.device | str,
) -> Callable[[np.ndarray], np.ndarray]:
    """Evaluate one complete sequence with fixed weights, no gradients or state.

    Training and evaluation are sequential in ``train_neural``. The returned
    callable refers to this model and must not run concurrently with optimizer
    updates. It validates device agreement instead of silently moving the model.
    """
    device = torch.device(device)
    parameter_device = next(model.parameters()).device
    if parameter_device.type != device.type or (
        device.index is not None and parameter_device.index != device.index
    ):
        raise ValueError("predictor device differs from the model device")

    def predict_sequence(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES):
            raise ValueError("scaled inputs must be float32 [time, 112]")
        if not np.isfinite(x).all():
            raise ValueError("inputs contain NaN or Inf")
        was_training = model.training
        model.eval()
        prediction = np.empty((len(x), 2), dtype=np.float32)
        try:
            with torch.inference_mode():
                for start in range(0, len(x), 256):
                    # Copy also supports read-only store memmaps without warnings.
                    chunk = torch.tensor(x[start:start + 256], device=device)
                    output, _ = model.forward_chunk(chunk.unsqueeze(0))
                    prediction[start:start + len(chunk)] = output[0].cpu().numpy()
        finally:
            model.train(was_training)
        if not np.isfinite(prediction).all():
            raise FloatingPointError("MLP prediction contains NaN or Inf")
        return prediction

    return predict_sequence
