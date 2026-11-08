"""T05 causal feature bank and fail-closed protocol helpers.

This module is deliberately data-source agnostic.  It transforms one complete
sequence (or one row at a time), estimates bounded stage resources and validates
the repository-owned T05 candidate.  Opening Parquet data and fitting LightGBM
belong to the separately authorized runner.
"""

from __future__ import annotations

from collections import deque
import hashlib
import json
from pathlib import Path
import tomllib
from typing import Iterable

import numpy as np

from .features import FEATURE_NAMES


RAW_DIM = len(FEATURE_NAMES)
WARMUP_STEPS = 99
PAIR_DIM = (RAW_DIM - 8) // 2
RATIO_EPSILON = np.float32(1e-6)
EMA_PERIODS = (16, 128)
LAG_HORIZONS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
ROLLING_HORIZONS = (4, 16, 64, 256)
SELECTED_CHANNEL_NAMES = (
    "i0_p0", "i0_p21", "i0_v0", "i0_v21",
    "i1_p0", "i1_p21", "i1_v0", "i1_v21",
)
SELECTED_CHANNEL_INDICES = tuple(FEATURE_NAMES.index(name) for name in SELECTED_CHANNEL_NAMES)

CONTROL_LAYOUTS = {
    "RAW": ("raw",),
    "RAW-DIFF": ("raw", "diff1"),
    "RAW-DIFF-EMA16": ("raw", "diff1", "ema16"),
    "X1": ("raw", "diff1", "ema16", "ema128"),
}
CANDIDATE_LAYOUTS = {
    "X1+REL-LINEAR": (*CONTROL_LAYOUTS["X1"], "rel_linear"),
    "X1+REL-NONLINEAR": (*CONTROL_LAYOUTS["X1"], "rel_nonlinear"),
    "X1+LAGS": (*CONTROL_LAYOUTS["X1"], "lags"),
    "X1+ROLLING-EW": (*CONTROL_LAYOUTS["X1"], "rolling_ew"),
    "X1+STATE-A": (*CONTROL_LAYOUTS["X1"], "state_a"),
    "X1+PREFIX": (*CONTROL_LAYOUTS["X1"], "prefix"),
}
LAYOUTS = {**CONTROL_LAYOUTS, **CANDIDATE_LAYOUTS}


def _pair_suffixes() -> tuple[str, ...]:
    left = FEATURE_NAMES[:PAIR_DIM]
    right = FEATURE_NAMES[PAIR_DIM:2 * PAIR_DIM]
    suffixes = tuple(name.removeprefix("i0_") for name in left)
    if tuple(name.removeprefix("i1_") for name in right) != suffixes:
        raise RuntimeError("canonical i0/i1 feature groups are not matched")
    return suffixes


PAIR_SUFFIXES = _pair_suffixes()


def _component_names(component: str) -> tuple[str, ...]:
    if component == "raw":
        return tuple(f"raw:{name}" for name in FEATURE_NAMES)
    if component == "diff1":
        return tuple(f"diff1:{name}" for name in FEATURE_NAMES)
    if component in {"ema16", "ema128"}:
        return tuple(f"{component}:{name}" for name in FEATURE_NAMES)
    if component == "rel_linear":
        return tuple(f"pair_sum:{name}" for name in PAIR_SUFFIXES) + tuple(
            f"pair_diff:{name}" for name in PAIR_SUFFIXES
        )
    if component == "rel_nonlinear":
        return (
            tuple(f"pair_norm:{name}" for name in PAIR_SUFFIXES)
            + tuple(f"pair_product:{name}" for name in PAIR_SUFFIXES)
            + tuple(f"pair_contrast:{name}" for name in PAIR_SUFFIXES)
        )
    if component == "lags":
        return tuple(
            f"lag{lag}:{name}"
            for lag in LAG_HORIZONS
            for name in SELECTED_CHANNEL_NAMES
        )
    if component == "rolling_ew":
        return tuple(
            f"{stat}{window}:{name}"
            for window in ROLLING_HORIZONS
            for stat in ("mean", "std", "range", "slope", "ewmean", "ewstd")
            for name in SELECTED_CHANNEL_NAMES
        )
    if component == "state_a":
        groups = tuple(
            f"i{instrument}_{group}_rms"
            for instrument in range(2)
            for group in ("p", "v", "dp", "dv")
        )
        return tuple(f"{group}*a{index}" for group in groups for index in range(8))
    if component == "prefix":
        return tuple(
            f"prefix_{stat}:{name}"
            for stat in ("mean", "std", "delta", "rms")
            for name in SELECTED_CHANNEL_NAMES
        )
    raise KeyError(component)


COMPONENT_NAMES = {
    component: _component_names(component)
    for component in {item for layout in LAYOUTS.values() for item in layout}
}


def feature_names(layout: str) -> tuple[str, ...]:
    """Return the exact, frozen column order for one T05 layout."""
    try:
        components = LAYOUTS[layout]
    except KeyError as error:
        raise ValueError(f"unknown T05 layout: {layout}") from error
    return tuple(name for component in components for name in COMPONENT_NAMES[component])


def feature_count(layout: str) -> int:
    return len(feature_names(layout))


class _RollingWindow:
    """O(channels) causal rolling and exponentially weighted statistics."""

    def __init__(self, window: int, channels: int):
        self.window = window
        self.channels = channels
        self.buffer = np.zeros((window, channels), dtype=np.float32)
        self.position = 0
        self.count = 0
        self.total = np.zeros(channels, dtype=np.float64)
        self.total2 = np.zeros(channels, dtype=np.float64)
        self.total_xy = np.zeros(channels, dtype=np.float64)
        self.minimum = [deque() for _ in range(channels)]
        self.maximum = [deque() for _ in range(channels)]
        self.ew_mean = np.zeros(channels, dtype=np.float64)
        self.ew_var = np.zeros(channels, dtype=np.float64)
        self.alpha = 2.0 / (window + 1.0)

    @staticmethod
    def _integer_sum(start: int, stop: int) -> float:
        count = stop - start + 1
        return count * (start + stop) / 2.0

    @staticmethod
    def _squares_to(value: int) -> float:
        if value < 0:
            return 0.0
        return value * (value + 1) * (2 * value + 1) / 6.0

    def update(self, step: int, values: np.ndarray) -> np.ndarray:
        values64 = values.astype(np.float64, copy=False)
        expired_step = step - self.window
        if self.count == self.window:
            expired = self.buffer[self.position].astype(np.float64, copy=False)
            self.total -= expired
            self.total2 -= expired * expired
            self.total_xy -= expired_step * expired
        else:
            self.count += 1
        self.buffer[self.position] = values
        self.position = (self.position + 1) % self.window
        self.total += values64
        self.total2 += values64 * values64
        self.total_xy += step * values64

        for channel, value in enumerate(values64):
            low, high = self.minimum[channel], self.maximum[channel]
            while low and low[0][0] <= expired_step:
                low.popleft()
            while high and high[0][0] <= expired_step:
                high.popleft()
            while low and low[-1][1] >= value:
                low.pop()
            while high and high[-1][1] <= value:
                high.pop()
            low.append((step, float(value)))
            high.append((step, float(value)))

        mean = self.total / self.count
        variance = np.maximum(self.total2 / self.count - mean * mean, 0.0)
        ranges = np.fromiter(
            (high[0][1] - low[0][1] for low, high in zip(self.minimum, self.maximum)),
            dtype=np.float64,
            count=self.channels,
        )
        if self.count < 2:
            slope = np.zeros(self.channels, dtype=np.float64)
        else:
            first = step - self.count + 1
            sum_x = self._integer_sum(first, step)
            sum_x2 = self._squares_to(step) - self._squares_to(first - 1)
            denominator = self.count * sum_x2 - sum_x * sum_x
            slope = (self.count * self.total_xy - sum_x * self.total) / denominator

        if step == 0:
            self.ew_mean[:] = values64
            self.ew_var.fill(0.0)
        else:
            delta = values64 - self.ew_mean
            self.ew_mean += self.alpha * delta
            self.ew_var = (1.0 - self.alpha) * (
                self.ew_var + self.alpha * delta * delta
            )
        result = np.concatenate(
            (mean, np.sqrt(variance), ranges, slope, self.ew_mean, np.sqrt(self.ew_var))
        ).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite rolling feature")
        return result

    def payload_bytes(self) -> int:
        arrays = (self.buffer, self.total, self.total2, self.total_xy, self.ew_mean, self.ew_var)
        return sum(array.nbytes for array in arrays)


class T05FeatureStream:
    """Stateful causal transformer; create a new instance at every ``seq_ix``."""

    def __init__(self, layout: str):
        if layout not in LAYOUTS:
            raise ValueError(f"unknown T05 layout: {layout}")
        self.layout = layout
        self.components = LAYOUTS[layout]
        self.step_index = 0
        self.previous = np.zeros(RAW_DIM, dtype=np.float32)
        self.ema16 = np.zeros(RAW_DIM, dtype=np.float32)
        self.ema128 = np.zeros(RAW_DIM, dtype=np.float32)
        selected = len(SELECTED_CHANNEL_INDICES)
        self.lag_buffer = (
            np.zeros((max(LAG_HORIZONS), selected), dtype=np.float32)
            if "lags" in self.components else None
        )
        self.rolling = (
            tuple(_RollingWindow(window, selected) for window in ROLLING_HORIZONS)
            if "rolling_ew" in self.components else ()
        )
        self.prefix_sum = np.zeros(selected, dtype=np.float64)
        self.prefix_sum2 = np.zeros(selected, dtype=np.float64)
        self.prefix_first = np.zeros(selected, dtype=np.float32)
        self.prefix_value = np.zeros(4 * selected, dtype=np.float32)
        self.prefix_ready = False

    @staticmethod
    def _state_a(row: np.ndarray) -> np.ndarray:
        groups = []
        offset = 0
        for _instrument in range(2):
            for count in (22, 22, 4, 4):
                values = row[offset:offset + count].astype(np.float64, copy=False)
                groups.append(np.sqrt(np.mean(values * values)))
                offset += count
        interactions = np.asarray(groups, dtype=np.float64)[:, None] * row[-8:].astype(
            np.float64, copy=False
        )[None, :]
        result = interactions.reshape(-1).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite state/a interaction")
        return result

    def _prefix(self, selected: np.ndarray, step: int) -> np.ndarray:
        if step < WARMUP_STEPS:
            values64 = selected.astype(np.float64, copy=False)
            if step == 0:
                self.prefix_first[:] = selected
            self.prefix_sum += values64
            self.prefix_sum2 += values64 * values64
            if step == WARMUP_STEPS - 1:
                count = float(WARMUP_STEPS)
                mean = self.prefix_sum / count
                std = np.sqrt(np.maximum(self.prefix_sum2 / count - mean * mean, 0.0))
                delta = values64 - self.prefix_first.astype(np.float64, copy=False)
                rms = np.sqrt(self.prefix_sum2 / count)
                self.prefix_value[:] = np.concatenate((mean, std, delta, rms)).astype(np.float32)
                self.prefix_ready = True
        return self.prefix_value.copy() if self.prefix_ready else np.zeros_like(self.prefix_value)

    def step(self, raw_row: np.ndarray) -> np.ndarray:
        """Consume the current row and emit features using no future state."""
        row = np.asarray(raw_row)
        if row.dtype != np.float32 or row.shape != (RAW_DIM,) or not np.isfinite(row).all():
            raise ValueError(f"raw row must be finite float32 [{RAW_DIM}]")
        step = self.step_index
        if step == 0:
            diff = np.zeros(RAW_DIM, dtype=np.float32)
            self.ema16[:] = row
            self.ema128[:] = row
        else:
            diff = np.asarray(row - self.previous, dtype=np.float32)
            for period, state in zip(EMA_PERIODS, (self.ema16, self.ema128)):
                alpha = np.float32(2.0 / (period + 1.0))
                beta = np.float32(1.0) - alpha
                state[:] = alpha * row + beta * state

        values: dict[str, np.ndarray] = {
            "raw": row,
            "diff1": diff,
            "ema16": self.ema16.copy(),
            "ema128": self.ema128.copy(),
        }
        if "rel_linear" in self.components or "rel_nonlinear" in self.components:
            left = row[:PAIR_DIM]
            right = row[PAIR_DIM:2 * PAIR_DIM]
            if "rel_linear" in self.components:
                values["rel_linear"] = np.concatenate((left + right, left - right)).astype(np.float32)
            if "rel_nonlinear" in self.components:
                left64, right64 = left.astype(np.float64), right.astype(np.float64)
                contrast = (left64 - right64) / (
                    np.abs(left64) + np.abs(right64) + float(RATIO_EPSILON)
                )
                values["rel_nonlinear"] = np.concatenate((
                    np.hypot(left64, right64), left64 * right64, contrast,
                )).astype(np.float32)

        selected = row[np.asarray(SELECTED_CHANNEL_INDICES)]
        if "lags" in self.components:
            lagged = []
            assert self.lag_buffer is not None
            for lag in LAG_HORIZONS:
                lagged.append(
                    self.lag_buffer[(step - lag) % len(self.lag_buffer)].copy()
                    if step >= lag else np.zeros_like(selected)
                )
            values["lags"] = np.concatenate(lagged)
            self.lag_buffer[step % len(self.lag_buffer)] = selected
        if "rolling_ew" in self.components:
            values["rolling_ew"] = np.concatenate(
                tuple(window.update(step, selected) for window in self.rolling)
            )
        if "state_a" in self.components:
            values["state_a"] = self._state_a(row)
        if "prefix" in self.components:
            values["prefix"] = self._prefix(selected, step)

        result = np.ascontiguousarray(np.concatenate([values[name] for name in self.components]), dtype=np.float32)
        if result.shape != (feature_count(self.layout),) or not np.isfinite(result).all():
            raise ValueError("invalid T05 feature row")
        self.previous[:] = row
        self.step_index += 1
        return result

    def payload_bytes(self) -> int:
        arrays = (
            self.previous, self.ema16, self.ema128, self.prefix_sum,
            self.prefix_sum2, self.prefix_first, self.prefix_value,
        )
        total = sum(array.nbytes for array in arrays)
        if self.lag_buffer is not None:
            total += self.lag_buffer.nbytes
        total += sum(window.payload_bytes() for window in self.rolling)
        return total


def transform_sequence(raw: np.ndarray, layout: str) -> np.ndarray:
    """Transform one sequence and reset state unconditionally at its boundary."""
    rows = np.asarray(raw)
    if rows.dtype != np.float32 or rows.ndim != 2 or rows.shape[1] != RAW_DIM:
        raise ValueError(f"raw sequence must be float32 [rows,{RAW_DIM}]")
    if len(rows) == 0 or not np.isfinite(rows).all():
        raise ValueError("raw sequence must be nonempty and finite")
    stream = T05FeatureStream(layout)
    output = np.empty((len(rows), feature_count(layout)), dtype=np.float32)
    for index, row in enumerate(rows):
        output[index] = stream.step(row)
    return output


def transform_chunks(chunks: Iterable[np.ndarray], layout: str) -> np.ndarray:
    """Streaming helper used by runtime and chunk-boundary parity tests."""
    stream = T05FeatureStream(layout)
    output = []
    for chunk in chunks:
        rows = np.asarray(chunk)
        if rows.dtype != np.float32 or rows.ndim != 2 or rows.shape[1] != RAW_DIM:
            raise ValueError(f"chunk must be float32 [rows,{RAW_DIM}]")
        output.extend(stream.step(row) for row in rows)
    if not output:
        raise ValueError("at least one row is required")
    return np.stack(output)


def resource_projection(
    layout: str,
    *,
    fit_sequences: int = 512,
    tune_sequences: int = 128,
    scored_rows_per_sequence: int = 19_901,
) -> dict:
    """Conservative spool/bin projection; no data or learned state is opened."""
    if any(type(value) is not int or value <= 0 for value in (
        fit_sequences, tune_sequences, scored_rows_per_sequence,
    )):
        raise ValueError("resource counts must be positive integers")
    width = feature_count(layout)
    rows = (fit_sequences + tune_sequences) * scored_rows_per_sequence
    spool = rows * width * np.dtype(np.float32).itemsize
    # max_bin<=255 stores one byte per binned value; 35% covers row/bin metadata.
    binned_upper = int(np.ceil(rows * width * 1.35))
    return {
        "layout": layout,
        "features": width,
        "fit_sequences": fit_sequences,
        "tune_sequences": tune_sequences,
        "scored_rows_per_sequence": scored_rows_per_sequence,
        "scratch_spool_bytes": spool,
        "estimated_binned_ram_upper_bytes": binned_upper,
        "stream_state_numeric_payload_bytes": T05FeatureStream(layout).payload_bytes(),
        "assumptions": {
            "spool": "fit+tune float32 scored rows; one layout at a time",
            "bins": "max_bin<=255, one-byte bins plus 35% metadata; must be replaced by live peak telemetry",
            "python_object_overhead_in_state": False,
        },
    }


def weighted_error_diversity(
    targets: np.ndarray,
    candidate: np.ndarray,
    control: np.ndarray,
    mask: np.ndarray,
) -> dict:
    """Matched evaluation-only error correlation; never an inference feature."""
    y = np.asarray(targets, dtype=np.float32)
    a = np.asarray(candidate, dtype=np.float32)
    b = np.asarray(control, dtype=np.float32)
    selected = np.asarray(mask)
    if y.ndim != 2 or y.shape[1] != 2 or a.shape != y.shape or b.shape != y.shape:
        raise ValueError("targets and predictions must be matching [rows,2] arrays")
    if selected.dtype != np.bool_ or selected.shape != (len(y),):
        raise ValueError("mask must be bool [rows]")
    if not (np.isfinite(y[selected]).all() and np.isfinite(a[selected]).all() and np.isfinite(b[selected]).all()):
        raise ValueError("selected evaluation values must be finite")
    y = np.clip(y[selected], -2, 2).astype(np.float64)
    a = np.clip(a[selected], -2, 2).astype(np.float64)
    b = np.clip(b[selected], -2, 2).astype(np.float64)
    if not len(y):
        raise ValueError("no selected evaluation rows")
    weights = np.abs(y)
    result = {"rows": len(y), "targets": []}
    for target in range(2):
        weight = weights[:, target]
        total = float(weight.sum())
        if total <= 0:
            raise ValueError(f"t{target} has no positive official weight")
        error_a, error_b = a[:, target] - y[:, target], b[:, target] - y[:, target]
        mean_a = float(np.dot(weight, error_a) / total)
        mean_b = float(np.dot(weight, error_b) / total)
        da, db = error_a - mean_a, error_b - mean_b
        va = float(np.dot(weight, da * da) / total)
        vb = float(np.dot(weight, db * db) / total)
        correlation = 0.0 if va <= 1e-16 or vb <= 1e-16 else float(
            np.dot(weight, da * db) / total / np.sqrt(va * vb)
        )
        result["targets"].append({
            "target": f"t{target}",
            "weighted_error_correlation": float(np.clip(correlation, -1.0, 1.0)),
            "weighted_mean_absolute_disagreement": float(
                np.dot(weight, np.abs(a[:, target] - b[:, target])) / total
            ),
            "candidate_weighted_error_rmse": float(np.sqrt(va + mean_a * mean_a)),
            "control_weighted_error_rmse": float(np.sqrt(vb + mean_b * mean_b)),
        })
    return result


def canonical_hash(value) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_candidate(
    root: str | Path,
    *,
    config_name: str = "configs/experiment_t05_relational_boosting_v1.toml",
    split_name: str = "configs/experiment_t05_relational_boosting_v1.split.candidate.json",
) -> dict:
    """Validate the static candidate without reading artifacts or external data."""
    root = Path(root).resolve()
    config_path, split_path = root / config_name, root / split_name
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    source_path = root / split["source_manifest"]
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if file_hash(source_path) != split["source_manifest_sha256"]:
        raise ValueError("T05 source split manifest SHA changed")
    roles = split["source_roles"]
    memberships = {role: source["memberships"][role] for role in roles}
    if canonical_hash(memberships) != split["membership_sha256"]:
        raise ValueError("T05 ordered membership binding changed")
    flat = [int(item) for role in roles for item in memberships[role]]
    if len(flat) != len(set(flat)):
        raise ValueError("T05 fit/tune/compare memberships overlap")
    u512_path = root / split["comparison_manifest"]
    u512 = json.loads(u512_path.read_text(encoding="utf-8"))
    if file_hash(u512_path) != split["comparison_manifest_sha256"]:
        raise ValueError("U512 manifest SHA changed")
    overlap = sorted(set(flat) & set(map(int, u512["ordered_seq_ix"])))
    if overlap:
        raise ValueError("T05 internal memberships overlap U512")
    expected_layouts = list(CONTROL_LAYOUTS) + list(CANDIDATE_LAYOUTS)
    if config["features"]["layouts"] != expected_layouts:
        raise ValueError("T05 config layout order differs from implementation")
    if config["features"]["selected_channels"] != list(SELECTED_CHANNEL_NAMES):
        raise ValueError("T05 selected channels differ from implementation")
    if config["features"]["lags"] != list(LAG_HORIZONS):
        raise ValueError("T05 lags differ from implementation")
    if config["features"]["rolling_horizons"] != list(ROLLING_HORIZONS):
        raise ValueError("T05 rolling horizons differ from implementation")
    blockers = list(split.get("freeze_blockers", []))
    q_distribution = split.get("q_distribution")
    expected_counts = {"fit": 512, "tune": 128, "compare": 256}
    if not isinstance(q_distribution, dict) or set(q_distribution) != set(expected_counts):
        blockers.append("exact split q distribution is not frozen")
    else:
        for role, total in expected_counts.items():
            counts = q_distribution[role]
            if (not isinstance(counts, list) or len(counts) != 4
                    or any(type(value) is not int or value < 0 for value in counts)
                    or sum(counts) != total):
                raise ValueError(f"invalid T05 q distribution for {role}")
    control_sha = config["comparison"].get("control_artifact_sha256", "")
    if (not isinstance(control_sha, str) or len(control_sha) != 64
            or any(character not in "0123456789abcdef" for character in control_sha)):
        blockers.append("A16 control artifact SHA is not frozen")
    if not config["execution"].get("run_permission", False):
        blockers.append("separate T05 run permission is absent")
    return {
        "status": "candidate_valid_hold" if blockers else "candidate_valid",
        "config_sha256": file_hash(config_path),
        "split_candidate_sha256": file_hash(split_path),
        "source_split_sha256": file_hash(source_path),
        "membership_sha256": split["membership_sha256"],
        "membership_counts": {role: len(values) for role, values in memberships.items()},
        "q_distribution": q_distribution,
        "u512_overlap_count": 0,
        "layouts": {layout: feature_count(layout) for layout in expected_layouts},
        "blockers": list(dict.fromkeys(blockers)),
        "external_data_read": False,
        "artifact_read": False,
        "fit_started": False,
    }

