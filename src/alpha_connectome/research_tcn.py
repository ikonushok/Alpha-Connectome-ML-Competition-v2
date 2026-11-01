"""The fixed W1-TCN recipe from ``configs/pilot_wave1.toml``.

Public integration API
----------------------
``build_model(seed=17)`` creates a float32 CPU model with a private CPU RNG.
``model.forward_chunk(x, state=None)`` accepts [batch, time, 112] and returns
raw [batch, time, 2] predictions and None. ``initial_state(batch=None,
device=None)`` is None (the optional arguments match the common trainer), and
``context_steps`` is 252. The trainer must prepend up to 252 actual preceding
scaled rows to each training chunk, recompute them with current weights, and
apply loss only to the new rows. The model never caches training activations.

``model.forward_stream(x, state=None)`` is inference only. It returns predictions
and twelve per-convolution input buffers, grouped into six pairs. Pass the
returned state to the next consecutive chunk; pass None at each sequence start.
Weights must remain fixed while carrying this state. Every real row, including
warmup and unscored rows, must be passed to the model.

``make_predictor(model, device=None)`` returns ``predict_sequence(x)`` for a
float32 NumPy [time, 112] array. Each call resets state, processes all rows in
256-row streaming chunks, and returns raw float32 [time, 2]. Inputs already
have the shared Fit-only X0 scaling; this module neither scales nor clips.
The common trainer owns determinism/backend settings, loss, scoring and
checkpoint selection. The coordinator owns provenance and the Compare barrier.
Imports/model construction do not access data or fit. The explicit CLI
``python -m alpha_connectome.research_tcn --attempt 1`` binds source/version/
protocol/scaler hashes before delegating Fit/Tune to the common trainer; it
requires the coordinator's ready P1 store and never opens Compare.
"""

from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .features import FEATURE_NAMES, TARGET_NAMES


INPUT_SIZE = len(FEATURE_NAMES)
CHANNELS = 64
KERNEL_SIZE = 3
DILATIONS = (1, 2, 4, 8, 16, 32)
CONTEXT_STEPS = 2 * (KERNEL_SIZE - 1) * sum(DILATIONS)
STREAM_CHUNK_STEPS = 256
StreamState = tuple[tuple[torch.Tensor, torch.Tensor], ...]


class _ResidualBlock(nn.Module):
    def __init__(self, input_channels: int, dilation: int) -> None:
        super().__init__()
        self.left_context = (KERNEL_SIZE - 1) * dilation
        self.conv1 = nn.Conv1d(
            input_channels, CHANNELS, KERNEL_SIZE, dilation=dilation,
            bias=True, device="cpu", dtype=torch.float32,
        )
        self.conv2 = nn.Conv1d(
            CHANNELS, CHANNELS, KERNEL_SIZE, dilation=dilation,
            bias=True, device="cpu", dtype=torch.float32,
        )
        self.residual = (
            nn.Conv1d(
                input_channels, CHANNELS, 1, bias=True,
                device="cpu", dtype=torch.float32,
            )
            if input_channels != CHANNELS else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(self.conv1(F.pad(x, (self.left_context, 0))))
        hidden = F.relu(self.conv2(F.pad(hidden, (self.left_context, 0))))
        return F.relu(hidden + self.residual(x))

    def stream(
        self, x: torch.Tensor, buffers: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        first_input = torch.cat((buffers[0], x), dim=-1)
        hidden = F.relu(self.conv1(first_input))
        second_input = torch.cat((buffers[1], hidden), dim=-1)
        hidden = F.relu(self.conv2(second_input))
        # Clones own only the bounded history, not the entire previous chunk.
        next_buffers = (
            first_input[..., -self.left_context:].clone(),
            second_input[..., -self.left_context:].clone(),
        )
        return F.relu(hidden + self.residual(x)), next_buffers


class TCN(nn.Module):
    """Six causal residual blocks, receptive field 253, pointwise linear head."""

    context_steps = CONTEXT_STEPS
    receptive_field = CONTEXT_STEPS + 1
    input_size = INPUT_SIZE

    def __init__(self, seed: int = 17) -> None:
        super().__init__()
        # Module constructors draw their default weights from the global RNG.
        # Preserve that RNG and replace every parameter using the recipe RNG.
        with torch.random.fork_rng(devices=[]):
            self.blocks = nn.ModuleList(
                _ResidualBlock(INPUT_SIZE if i == 0 else CHANNELS, dilation)
                for i, dilation in enumerate(DILATIONS)
            )
            self.head = nn.Linear(
                CHANNELS, len(TARGET_NAMES), bias=True,
                device="cpu", dtype=torch.float32,
            )
        generator = torch.Generator(device="cpu").manual_seed(seed)
        for block in self.blocks:
            layers = [block.conv1, block.conv2]
            if isinstance(block.residual, nn.Conv1d):
                layers.append(block.residual)
            for layer in layers:
                nn.init.kaiming_uniform_(
                    layer.weight, a=0, mode="fan_in", nonlinearity="relu",
                    generator=generator,
                )
                nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.head.weight, gain=1, generator=generator)
        nn.init.zeros_(self.head.bias)

    def initial_state(
        self, batch: int | None = None, device: str | torch.device | None = None
    ) -> None:
        """Training uses recomputed input context, not carried hidden state."""
        return None

    def _check_input(self, x: torch.Tensor) -> None:
        if x.ndim != 3 or x.shape[-1] != INPUT_SIZE or x.shape[0] < 1:
            raise ValueError(f"Expected [positive batch, time, {INPUT_SIZE}] input")
        if x.dtype != torch.float32 or self.head.weight.dtype != torch.float32:
            raise TypeError("W1-TCN requires float32 inputs and parameters")
        if x.device != self.head.weight.device:
            raise ValueError("Input and model must be on the same device")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._check_input(x)
        if x.shape[1] == 0:
            return x.new_empty((x.shape[0], 0, len(TARGET_NAMES)))
        hidden = x.transpose(1, 2)
        for block in self.blocks:
            hidden = block(hidden)
        return self.head(hidden.transpose(1, 2))

    def forward_chunk(
        self, x: torch.Tensor, state: None = None
    ) -> tuple[torch.Tensor, None]:
        """Compute all supplied rows, including any trainer-prepended context."""
        if state is not None:
            raise ValueError("Training TCN chunks require state=None and real input context")
        return self(x), None

    def _stream_state(self, x: torch.Tensor) -> StreamState:
        return tuple(
            (
                x.new_zeros((x.shape[0], block.conv1.in_channels, block.left_context)),
                x.new_zeros((x.shape[0], CHANNELS, block.left_context)),
            )
            for block in self.blocks
        )

    def _check_state(self, x: torch.Tensor, state: StreamState) -> None:
        if len(state) != len(self.blocks):
            raise ValueError("Expected one pair of convolution buffers per block")
        for block, pair in zip(self.blocks, state, strict=True):
            if len(pair) != 2:
                raise ValueError("Expected two input buffers per block")
            for channels, buffer in zip(
                (block.conv1.in_channels, CHANNELS), pair, strict=True
            ):
                if buffer.shape != (x.shape[0], channels, block.left_context):
                    raise ValueError("Streaming buffer shape does not match input batch")
                if buffer.dtype != x.dtype or buffer.device != x.device:
                    raise ValueError("Streaming buffer dtype/device does not match input")

    @torch.no_grad()
    def forward_stream(
        self, x: torch.Tensor, state: StreamState | None = None
    ) -> tuple[torch.Tensor, StreamState]:
        """Continue one sequence with fixed weights; None starts a new sequence."""
        self._check_input(x)
        if state is None:
            state = self._stream_state(x)
        else:
            self._check_state(x, state)
        if x.shape[1] == 0:
            return x.new_empty((x.shape[0], 0, len(TARGET_NAMES))), state
        hidden = x.transpose(1, 2)
        next_state = []
        for block, buffers in zip(self.blocks, state, strict=True):
            hidden, buffers = block.stream(hidden, buffers)
            next_state.append(buffers)
        return self.head(hidden.transpose(1, 2)), tuple(next_state)


def build_model(seed: int = 17) -> TCN:
    """Build the exact CPU float32 W1-TCN, preserving the global CPU RNG."""
    return TCN(seed=seed)


def make_predictor(
    model: TCN, device: str | torch.device | None = None
) -> Callable[[np.ndarray], np.ndarray]:
    """Create a sequence-resetting predictor; score/clipping belong to evaluate."""
    if device is not None:
        model.to(device=device)
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise TypeError("W1-TCN inference requires float32 parameters")
    model.eval()

    def predict_sequence(x: np.ndarray) -> np.ndarray:
        values = np.asarray(x)
        if values.ndim != 2 or values.shape[1] != INPUT_SIZE:
            raise ValueError(f"Expected [time, {INPUT_SIZE}] scaled X0 input")
        if values.dtype != np.float32:
            raise TypeError("W1-TCN inference requires already-scaled float32 X0")
        if not np.isfinite(values).all():
            raise ValueError("W1-TCN inputs must be finite")
        result = np.empty((len(values), len(TARGET_NAMES)), dtype=np.float32)
        state = None
        with torch.inference_mode():
            for start in range(0, len(values), STREAM_CHUNK_STEPS):
                stop = min(start + STREAM_CHUNK_STEPS, len(values))
                # Copy supports read-only cache arrays without aliasing warnings.
                chunk = torch.tensor(
                    values[start:stop], dtype=torch.float32,
                    device=model.head.weight.device,
                ).unsqueeze(0)
                pred, state = model.forward_stream(chunk, state)
                if pred.dtype != torch.float32:
                    raise TypeError("W1-TCN output must remain float32; disable autocast")
                result[start:stop] = pred.squeeze(0).cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("W1-TCN predictions must be finite")
        return result

    return predict_sequence


def main() -> None:
    """Fit/Tune entry point; the coordinator admits execution and owns Compare."""
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Train the fixed W1-TCN on Fit/Tune")
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.attempt < 1:
        parser.error("--attempt must be positive")

    from .research import ResearchStore, bind_attempt
    from . import research_neural

    directory = bind_attempt(
        "W1-TCN", [Path(__file__).resolve(), Path(research_neural.__file__).resolve()],
        attempt=args.attempt,
    )
    binding = json.loads((directory / "binding.json").read_text(encoding="utf-8"))
    store = ResearchStore(stage="P1")
    result = research_neural.train_neural(
        store, "W1-TCN", build_model(seed=17), directory / "training",
        lambda fixed_model: make_predictor(fixed_model, "cuda"),
        provenance=binding,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
