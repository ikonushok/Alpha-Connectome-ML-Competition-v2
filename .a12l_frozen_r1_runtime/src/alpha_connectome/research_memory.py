"""A2: identical one-block causal attention with windows 256 and 1024.

The SHA-bound F07 module stays unchanged. Only its window-dependent operations
are specialized here; layers, parameter order, initialization and training
semantics are inherited. Both windows have exactly the same initial state_dict.
Consequently a checkpoint's identity must include its frozen window recipe,
this module AND research_attention.py, not just the parameter SHA.

The shared trainer supplies min(start, window-1) scaled raw history plus 256
NEW rows, recomputes everything at current weights and scores only new rows.
There is no training K/V carry or stale-weight cache. AdamW state belongs to the
trainer, and must persist across updates independently of attention history.
Inference K/V is valid only for fixed weights within one sequence; the public
predictor owns a frozen snapshot and resets on each full-sequence call.

No file/data access, fitting, resource policy or production runtime is implicit.
"""

from __future__ import annotations

import torch  # Before modules that may load PyArrow on Windows.
import numpy as np

from .research_attention import (
    AttentionPredictor, HEADS, HEAD_DIM, INPUT_SIZE, KVState, PARAMETER_COUNT,
    PARITY_ATOL, PARITY_RTOL, QUERY_CHUNK_STEPS, ResearchAttention,
)

WINDOWS = (256, 1024)


class MemoryAttention(ResearchAttention):
    """F07 architecture; exactly window-1 past input rows plus the current row."""

    def __init__(self, seed: int = 17, window: int = 256) -> None:
        if type(window) is not int or window not in WINDOWS:
            raise ValueError("A2 window must be the integer 256 or 1024")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        super().__init__(seed)
        self._window = window
        self.initialization_seed = seed

    @property
    def window(self) -> int:
        return self._window

    @property
    def context_steps(self) -> int:
        return self.window - 1

    @property
    def receptive_field(self) -> int:
        return self.window

    def _attend(self, q, k, v, prefix: int):
        # Same operations/order as F07. Query tiling does NOT reset history.
        parts = []
        for start in range(0, q.shape[2], QUERY_CHUNK_STEPS):
            stop = min(start + QUERY_CHUNK_STEPS, q.shape[2])
            left = max(0, prefix + start - self.context_steps)
            right = prefix + stop
            query_positions = torch.arange(prefix + start, right, device=q.device)
            key_positions = torch.arange(left, right, device=q.device)
            lag = query_positions[:, None] - key_positions[None, :]
            allowed = (lag >= 0) & (lag < self.window)
            scores = q[:, :, start:stop] @ k[:, :, left:right].transpose(-2, -1)
            scores = scores * (HEAD_DIM ** -0.5)
            weights = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
            parts.append(weights @ v[:, :, left:right])
        return torch.cat(parts, dim=2).transpose(1, 2).contiguous().flatten(2)

    def forward_chunk(self, x: torch.Tensor, state=None):
        if state is not None:
            raise ValueError(
                f"training requires state=None and recomputed {self.context_steps}-row context"
            )
        return super().forward_chunk(x, state=None)

    def _check_state(self, x, state):
        if not isinstance(state, KVState):
            raise TypeError("stream state must be KVState")
        for value in state:
            if (not isinstance(value, torch.Tensor) or value.ndim != 4
                    or value.shape[:2] != (x.shape[0], HEADS)
                    or value.shape[2] > self.context_steps or value.shape[3] != HEAD_DIM):
                raise ValueError(f"K/V must be [batch,4,<={self.context_steps},32]")
            if value.dtype != torch.float32 or value.device != x.device:
                raise ValueError("K/V dtype/device must match float32 input")
        if state.keys.shape != state.values.shape:
            raise ValueError("K/V shapes must match")

    @torch.no_grad()
    def forward_stream(self, x: torch.Tensor, state: KVState | None = None):
        """Fixed-weight inference; caller resets state at every seq_ix boundary."""
        self._check_input(x)
        if state is None:
            shape = (x.shape[0], HEADS, 0, HEAD_DIM)
            state = KVState(x.new_empty(shape), x.new_empty(shape))
        self._check_state(x, state)
        if x.shape[1] == 0:
            return x.new_empty((x.shape[0], 0, self.head.out_features)), state
        z, q, k, v = self._project(x)
        prefix = state.keys.shape[2]
        k = torch.cat((state.keys, k), dim=2)
        v = torch.cat((state.values, v), dim=2)
        output = self._finish(z, self._attend(q, k, v, prefix))
        # Clone so bounded cache owns bounded storage; no retained input graph.
        next_state = KVState(k[:, :, -self.context_steps:].clone(),
                             v[:, :, -self.context_steps:].clone())
        return output, next_state


def build_model(seed: int = 17, window: int = 256) -> MemoryAttention:
    return MemoryAttention(seed=seed, window=window)


class MemoryPredictor(AttentionPredictor):
    """Reuse F07 snapshot/reset/float32 validation, with truthful A2 provenance."""

    def __init__(self, model: MemoryAttention, device=None):
        if not isinstance(model, MemoryAttention):
            raise TypeError("expected A2 MemoryAttention")
        super().__init__(model, device=device)
        self.provenance.update(
            recipe_id=f"P4-A2-W{model.window}-S{model.initialization_seed}",
            window=model.window, context_steps=model.context_steps,
            query_chunk_steps=QUERY_CHUNK_STEPS,
            cache_bytes_per_sequence=2 * HEADS * model.context_steps * HEAD_DIM * 4,
            source_modules=[__name__, ResearchAttention.__module__],
        )


def make_predictor(model: MemoryAttention, device=None) -> MemoryPredictor:
    return MemoryPredictor(model, device=device)


@torch.no_grad()
def check_synthetic_parity(model: MemoryAttention, *, steps: int = 20000) -> dict:
    """Compare bounded raw-context recomputation and fixed-weight K/V inference.

    Uses only local synthetic RNG, no files or weight/mode/thread mutation. The
    20k reference never supplies more than window-1+256 rows to forward_chunk.
    Independent dense causal-mask oracles and exact cutoff proofs are in tests;
    this receipt is a checkpoint-specific consistency check, not that oracle.
    The fixed F07 tolerances are used without adaptive retries or relaxation.
    """
    if not isinstance(model, MemoryAttention):
        raise TypeError("expected A2 MemoryAttention")
    if type(steps) is not int or steps < model.window + 1:
        raise ValueError("parity requires integer steps >= window+1")
    rng = np.random.default_rng(104729)
    values = rng.normal(0, 1, (steps, INPUT_SIZE)).astype(np.float32)
    values[::257] *= np.float32(10)
    values[steps // 2:steps // 2 + 99] = 0
    device = model.head.weight.device
    reference = np.empty((steps, 2), dtype=np.float32)
    max_recompute_rows = 0
    for start in range(0, steps, QUERY_CHUNK_STEPS):
        stop = min(start + QUERY_CHUNK_STEPS, steps)
        left = max(0, start - model.context_steps)
        x = torch.tensor(values[None, left:stop], device=device)
        output, state = model.forward_chunk(x, state=None)
        if state is not None:
            raise AssertionError("raw-context recomputation must not return training state")
        reference[start:stop] = output[0, start - left:].cpu().numpy()
        max_recompute_rows = max(max_recompute_rows, stop - left)

    predictor = make_predictor(model)
    predicted = predictor(values)
    np.testing.assert_allclose(predicted, reference, atol=PARITY_ATOL, rtol=PARITY_RTOL)

    # Include warmup, query-block and both window boundaries; then irregular
    # chunks bounded by 173 rows, never a hidden full-sequence attention matrix.
    cuts = sorted({0, 1, 98, 99, 100, 255, 256, 257,
                   model.window - 1, model.window, model.window + 1,
                   *range(0, steps, 173), steps})
    chunked = np.empty_like(reference)
    state = None
    max_cache_rows = 0
    for left, right in zip(cuts[:-1], cuts[1:]):
        chunked[left:right], state = predictor.forward_chunk(values[left:right], state)
        expected = min(right, model.context_steps)
        if state.keys.shape != (1, HEADS, expected, HEAD_DIM):
            raise AssertionError("incorrect bounded K/V shape")
        for cached in state:
            if cached.grad_fn is not None or cached.requires_grad:
                raise AssertionError("inference cache retained a gradient graph")
            if cached.untyped_storage().nbytes() != cached.numel() * cached.element_size():
                raise AssertionError("inference cache retained excess storage")
        max_cache_rows = max(max_cache_rows, expected)
    np.testing.assert_allclose(chunked, reference, atol=PARITY_ATOL, rtol=PARITY_RTOL)
    # Complete independent calls reset after another sequence, including warmup.
    predictor(np.zeros((99, INPUT_SIZE), dtype=np.float32))
    np.testing.assert_array_equal(predictor(values), predicted)
    np.testing.assert_allclose(predictor(values[:99]), reference[:99],
                               atol=PARITY_ATOL, rtol=PARITY_RTOL)
    return {
        "kind": "synthetic_bounded_recompute_kv_parity", "steps": steps,
        "window": model.window, "context_steps": model.context_steps,
        "device": str(device), "dtype": "float32", "torch_version": str(torch.__version__),
        "numpy_version": np.__version__, "atol": PARITY_ATOL, "rtol": PARITY_RTOL,
        "output_max_abs_error": float(np.max(np.abs(predicted - reference))),
        "chunked_output_max_abs_error": float(np.max(np.abs(chunked - reference))),
        "max_recompute_rows": max_recompute_rows, "max_cache_rows": max_cache_rows,
        "parameter_count": PARAMETER_COUNT,
        "scope": "synthetic checkpoint parity/reset/warmup; no real-data, quality or production claim",
    }
