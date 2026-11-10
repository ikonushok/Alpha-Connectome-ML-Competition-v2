"""Exact scientific primitives for the U512-clean T01-R refit.

The neural classes reproduce the retained legacy constructors.  T168 is a
NumPy transcription of the legacy C++ causal transition.  This module has no
data access and starts no work on import.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable

import numpy as np
import torch
from torch import nn

INPUT_SIZE = 112
SEQUENCE_LENGTH = 20_000
WARMUP = 99
LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


class LegacyGRU(nn.Module):
    """Legacy 2x64 GRU, including PyTorch's original seeded initialization."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self.seed = int(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.gru = nn.GRU(112, 64, num_layers=2, batch_first=True)
            self.head = nn.Linear(64, 2)

    def initial_state(self, batch: int, *, device, dtype=torch.float32):
        return torch.zeros((2, batch, 64), device=device, dtype=dtype)

    @staticmethod
    def detach_state(state):
        return state.detach()

    def forward_chunk(self, x, state=None):
        if x.ndim != 3 or x.shape[-1] != 112 or x.dtype != torch.float32:
            raise ValueError("x must be float32 [batch,time,112]")
        if state is None:
            state = self.initial_state(x.shape[0], device=x.device)
        values, state = self.gru(x, state)
        return self.head(values), state


def _affine_scan(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
    aa, bb, offset = a, b, 1
    while offset < a.shape[1]:
        pa = torch.cat((torch.ones_like(aa[:, :offset]), aa[:, :-offset]), 1)
        pb = torch.cat((torch.zeros_like(bb[:, :offset]), bb[:, :-offset]), 1)
        ca, cb = aa * pa, aa * pb + bb
        aa = torch.cat((aa[:, :offset], ca[:, offset:]), 1)
        bb = torch.cat((bb[:, :offset], cb[:, offset:]), 1)
        offset <<= 1
    return aa * h0[:, None, :] + bb


class LegacyMinGRUBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Linear(64, 64)
        self.candidate = nn.Linear(64, 64)

    def forward_chunk(self, x, state):
        z = torch.sigmoid(self.gate(x))
        seq = _affine_scan(1.0 - z, z * self.candidate(x), state)
        return x + seq, seq[:, -1]


class LegacyMinGRU(nn.Module):
    """Legacy residual width-64 minGRU with identity candidate (24,002 params)."""

    def __init__(self, seed: int = 17) -> None:
        super().__init__()
        self.seed = int(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.input_projection = nn.Linear(112, 64)
            self.blocks = nn.ModuleList([LegacyMinGRUBlock(), LegacyMinGRUBlock()])
            self.head = nn.Linear(64, 2)

    def initial_state(self, batch: int, *, device, dtype=torch.float32):
        return tuple(torch.zeros((batch, 64), device=device, dtype=dtype) for _ in range(2))

    @staticmethod
    def detach_state(state):
        return tuple(value.detach() for value in state)

    def forward_chunk(self, x, state=None):
        if x.ndim != 3 or x.shape[-1] != 112 or x.dtype != torch.float32:
            raise ValueError("x must be float32 [batch,time,112]")
        if state is None:
            state = self.initial_state(x.shape[0], device=x.device)
        values, carried = self.input_projection(x), []
        for block, old in zip(self.blocks, state, strict=True):
            values, last = block.forward_chunk(values, old)
            carried.append(last)
        return self.head(values), tuple(carried)


def weighted_mse(prediction, target, weight_mean, *, first_step: int):
    """Legacy loss: clipped targets, rows 0..98 update state but do not score."""
    begin = max(WARMUP - first_step, 0)
    if begin >= prediction.shape[1]:
        return prediction.sum() * 0.0
    y = target[:, begin:].clamp(-2.0, 2.0)
    weights = y.abs() / torch.as_tensor(weight_mean, device=y.device, dtype=torch.float32)
    return (weights * (prediction[:, begin:] - y).square()).mean()


class PairMoments:
    def __init__(self, features: int):
        self.weight = np.zeros(2, np.float64)
        self.mx = np.zeros((features, 2), np.float64)
        self.my = np.zeros(2, np.float64)
        self.xx = np.zeros_like(self.mx); self.yy = np.zeros(2, np.float64); self.xy = np.zeros_like(self.mx)

    def update(self, x, y, weights=None):
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        if not len(x): return
        w = np.ones_like(y) if weights is None else np.asarray(weights, np.float64)
        mass = w.sum(0); safe = np.maximum(mass, np.finfo(np.float64).tiny)
        mx = x[0, :, None] + (x - x[0]).T @ w / safe
        my = y[0] + ((y - y[0]) * w).sum(0) / safe
        xx, xy = np.empty_like(mx), np.empty_like(mx)
        for q in range(2):
            dx = x - mx[:, q]
            xx[:, q] = (w[:, q, None] * dx * dx).sum(0)
            xy[:, q] = (w[:, q, None] * dx * (y[:, q] - my[q])[:, None]).sum(0)
        yy = (w * (y - my) ** 2).sum(0); total = self.weight + mass
        ratio = np.divide(mass, total, out=np.zeros_like(mass), where=total > 0); factor = self.weight * ratio
        dx, dy = mx - self.mx, my - self.my
        self.xx += xx + dx * dx * factor; self.yy += yy + dy * dy * factor; self.xy += xy + dx * dy * factor
        self.mx += dx * ratio; self.my += dy * ratio; self.weight = total

    def correlation(self):
        safe = np.maximum(self.weight, np.finfo(np.float64).tiny)
        sx, sy = np.sqrt(np.maximum(self.xx, 0) / safe), np.sqrt(np.maximum(self.yy, 0) / safe)
        out = np.full_like(self.xx, np.nan); defined = (self.weight > 0) & (sx > 0) & (sy > 0)
        out[defined] = np.clip((self.xy / safe)[defined] / (sx * sy)[defined], -1, 1)
        return out


def select_t168_structure(sequences: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]], names: list[str]):
    """Select windows/anchors from exactly the ordered first 64 clean Fit sequences."""
    values = list(sequences)
    if len(values) != 64 or len(names) != 112:
        raise ValueError("selector requires exactly first64 sequences and 112 names")
    correlations = np.full((4, 10, 112, 2), np.nan); nonconstant = PairMoments(112)
    positions = np.arange(512, SEQUENCE_LENGTH)
    for block in range(4):
        moments = [PairMoments(112) for _ in LAGS]
        for x, y, mask in values[block * 16:(block + 1) * 16]:
            x, y = np.asarray(x, np.float64), np.clip(np.asarray(y, np.float64), -2, 2)
            nonconstant.update(x[mask], y[mask]); common = mask[positions]
            for i, lag in enumerate(LAGS):
                moments[i].update(x[positions][common] - x[positions - lag][common], y[positions][common], np.abs(y[positions][common]))
        correlations[block] = np.stack([m.correlation() for m in moments])
    finite = np.isfinite(correlations); stable = (finite.sum(0) >= 3) & (((correlations > 0).sum(0) >= 3) | ((correlations < 0).sum(0) >= 3))
    with np.errstate(all="ignore"):
        median = np.nanquantile(correlations, .5, axis=0)
    score_by_target = np.zeros((10, 2))
    for h in range(10):
        for q in range(2):
            top = np.sort(np.abs(median[h, :, q])[stable[h, :, q]])[::-1][:8]
            score_by_target[h, q] = np.quantile(top, .5) if len(top) else 0
    score = score_by_target.mean(1); windows = []
    for indices, fallback in ((range(5), 8), (range(5, 10), 64)):
        ids = list(indices); best = score[ids].max()
        windows.append(fallback if not stable[ids].any() else LAGS[ids[int(np.flatnonzero(score[ids] >= best - 1e-12)[0])]])
    component = np.where(stable, np.abs(median), 0).max(0).mean(1); is_nonconstant = nonconstant.xx[:, 0] > 0
    anchors = []
    for instrument in (0, 1):
        for family in ("p", "v", "dp", "dv"):
            prefix = f"i{instrument}_{family}"; columns = [i for i, n in enumerate(names) if n.startswith(prefix) and n[len(prefix):].isdigit()]
            if stable[:, columns, :].any(): anchors.append(columns[int(np.flatnonzero(component[columns] == component[columns].max())[0])])
            else: anchors.append(next(i for i in columns if is_nonconstant[i]))
    return {"windows": windows, "anchors": anchors, "anchor_names": [names[i] for i in anchors]}


class T168:
    """Exact float64-state/float32-output causal T168 transition."""

    def __init__(self, frozen: dict):
        self.windows = tuple(map(int, frozen["windows"])); self.anchors = tuple(map(int, frozen["anchors"]))
        self.mu = np.asarray(frozen["mean"], np.float64); self.sd = np.maximum(np.asarray(frozen["std"], np.float64), 1e-6)
        self.alpha = 1.0 - np.power(2.0, -1.0 / np.asarray(self.windows)); self.beta = 1.0 - self.alpha
        self.reset()

    def reset(self):
        self.rows = 0; self.history = np.zeros((512, 8), np.float64); self.first = np.zeros(8, np.float64)
        self.mean = np.zeros((2, 8), np.float64); self.var = np.zeros((2, 8), np.float64)

    def step(self, raw):
        raw = np.asarray(raw, np.float32); z = (raw[list(self.anchors)].astype(np.float64) - self.mu) / self.sd
        out = np.empty(168, np.float32); out[:112] = raw
        fresh = self.rows == 0; next_mean = np.empty_like(self.mean); next_var = np.empty_like(self.var)
        for a in range(8):
            t = out[112 + 7*a:119 + 7*a]
            if fresh:
                t[:] = 0; next_mean[:, a] = z[a]; next_var[:, a] = 0
            else:
                t[0] = z[a] - self.history[(self.rows - 1) % 512, a]
                for k, window in enumerate(self.windows):
                    previous = self.first[a] if self.rows < window else self.history[(self.rows - window) % 512, a]
                    column = 1 if k == 0 else 4; t[column] = z[a] - previous
                    diff = z[a] - self.mean[k, a]; weighted = self.alpha[k] * diff
                    next_mean[k, a] = self.mean[k, a] + weighted
                    next_var[k, a] = max(self.beta[k] * (self.var[k, a] + weighted * diff), 0.0)
                    t[column + 1] = np.clip((z[a] - next_mean[k, a]) / math.sqrt(next_var[k, a] + 1e-4), -10, 10)
                    t[column + 2] = math.sqrt(next_var[k, a])
        if fresh: self.first[:] = z
        self.history[self.rows % 512] = z; self.mean[:] = next_mean; self.var[:] = next_var; self.rows += 1
        if not np.isfinite(out).all(): raise FloatingPointError("nonfinite T168")
        return out

    def transform(self, raw):
        self.reset(); return np.stack([self.step(row) for row in np.asarray(raw, np.float32)])


def clipped_mean(parts, counts):
    """Frozen node arithmetic: sequential double sums, then clip/float32."""
    result = np.zeros_like(parts[0], np.float64)
    for part, count in zip(parts, counts, strict=True):
        value = np.asarray(part, np.float32).astype(np.float64)
        for _ in range(int(count)):
            result += value
    return np.clip(result / float(sum(counts)), -2, 2).astype(np.float32)


def _mg14_graph(leaves, mix, copy):
    """One graph shared by the synthetic reference and CUDA research backend."""
    forest, e10s17, e10s19, mingru, e12s17, e12s19, order2s17, order2s19 = leaves
    seed17 = mix([e10s17, order2s17], [1, 1]); seed19 = mix([e10s19, order2s19], [1, 1])
    early_gru = mix([seed17, seed19], [1, 1])
    early = copy(forest)
    early[..., 0] = mix([forest[..., 0], early_gru[..., 0], mingru[..., 0]], [0, 19, 1])
    early[..., 1] = mix([forest[..., 1], early_gru[..., 1], mingru[..., 1]], [3, 13, 4])
    e12 = mix([e12s17, e12s19], [1, 1]); late = mix([forest, e12, mingru], [5, 9, 6])
    result = copy(early); result[..., 0] = mix([early[..., 0], late[..., 0]], [7, 3])
    return result


def mg14_dag(leaves: list[np.ndarray]) -> np.ndarray:
    """Synthetic CPU reference for ABI6; research callers use mg14_dag_cuda."""
    if len(leaves) != 8 or len({np.asarray(x).shape for x in leaves}) != 1:
        raise ValueError("eight aligned leaves required")
    values = [np.asarray(value, np.float32) for value in leaves]
    return _mg14_graph(values, clipped_mean, np.copy)


def mg14_dag_cuda(leaves: list[torch.Tensor]) -> torch.Tensor:
    """Execute every frozen MG14 mixing node on CUDA, without CPU fallback."""
    if not torch.cuda.is_available():
        raise RuntimeError("MG14 research inference requires CUDA")
    if (len(leaves) != 8 or any(not isinstance(value, torch.Tensor) for value in leaves)
            or len({tuple(value.shape) for value in leaves}) != 1):
        raise ValueError("eight aligned CUDA tensor leaves required")
    if any(value.device.type != "cuda" for value in leaves):
        raise RuntimeError("MG14 research inference requires CUDA leaves")
    if len({value.device for value in leaves}) != 1 or any(value.dtype != torch.float32 for value in leaves):
        raise ValueError("MG14 leaves must share one CUDA device and float32 dtype")

    def mix(parts, counts):
        result = torch.zeros_like(parts[0], dtype=torch.float64)
        for part, count in zip(parts, counts, strict=True):
            value = part.to(dtype=torch.float64)
            for _ in range(int(count)):
                result.add_(value)
        return (result / float(sum(counts))).clamp(-2, 2).to(dtype=torch.float32)

    return _mg14_graph(leaves, mix, torch.clone)


def canonical_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
