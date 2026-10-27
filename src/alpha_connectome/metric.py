"""Streaming Global Weighted Pearson, independent of chunk boundaries."""

from __future__ import annotations

import numpy as np

from .features import TARGET_NAMES


def prediction_mask(need_prediction, is_scored=None) -> np.ndarray:
    need = np.asarray(need_prediction)
    if need.ndim != 1 or need.dtype != np.bool_:
        raise ValueError("need_prediction must be a one-dimensional boolean mask")
    if is_scored is None:
        return need.copy()
    scored = np.asarray(is_scored)
    if scored.shape != need.shape or scored.dtype != np.bool_:
        raise ValueError("is_scored must be a matching boolean mask")
    return need & scored


class GlobalWeightedPearson:
    """Merge centered float64 moments; never average sequence correlations."""

    def __init__(self) -> None:
        self.weight = np.zeros(2, dtype=np.float64)
        self.mean_y = np.zeros(2, dtype=np.float64)
        self.mean_p = np.zeros(2, dtype=np.float64)
        self.yy = np.zeros(2, dtype=np.float64)
        self.pp = np.zeros(2, dtype=np.float64)
        self.yp = np.zeros(2, dtype=np.float64)
        self.rows = 0

    def update(self, targets, predictions, need_prediction, is_scored=None) -> None:
        y = np.asarray(targets, dtype=np.float32)
        p = np.asarray(predictions, dtype=np.float32)
        mask = prediction_mask(need_prediction, is_scored)
        if y.shape != (len(mask), 2) or p.shape != y.shape:
            raise ValueError("targets and predictions must have shape (rows, 2)")
        y, p = y[mask], p[mask]
        if not np.isfinite(y).all() or not np.isfinite(p).all():
            raise ValueError("scored targets/predictions contain NaN or Inf")
        self.rows += len(y)
        if not len(y):
            return
        y = np.clip(y, -2, 2).astype(np.float64)
        p = np.clip(p, -2, 2).astype(np.float64)
        weight = np.abs(y)
        chunk_weight = weight.sum(axis=0)

        reference_rows = np.argmax(weight > 0, axis=0)
        reference_y = y[reference_rows, np.arange(2)]
        reference_p = p[reference_rows, np.arange(2)]
        mean_y = reference_y + np.divide(
            (weight * (y - reference_y)).sum(axis=0),
            chunk_weight,
            out=np.zeros(2),
            where=chunk_weight > 0,
        )
        mean_p = reference_p + np.divide(
            (weight * (p - reference_p)).sum(axis=0),
            chunk_weight,
            out=np.zeros(2),
            where=chunk_weight > 0,
        )
        dy, dp = y - mean_y, p - mean_p
        total = self.weight + chunk_weight
        ratio = np.divide(chunk_weight, total, out=np.zeros(2), where=total > 0)
        factor = self.weight * ratio
        delta_y, delta_p = mean_y - self.mean_y, mean_p - self.mean_p
        self.yy += (weight * dy * dy).sum(axis=0) + factor * delta_y**2
        self.pp += (weight * dp * dp).sum(axis=0) + factor * delta_p**2
        self.yp += (weight * dy * dp).sum(axis=0) + factor * delta_y * delta_p
        self.mean_y += ratio * delta_y
        self.mean_p += ratio * delta_p
        self.weight = total

    def result(self) -> dict:
        if not self.rows:
            raise ValueError("no rows selected by the scoring mask")
        sy = np.sqrt(
            np.divide(
                np.maximum(self.yy, 0),
                self.weight,
                out=np.zeros(2),
                where=self.weight > 0,
            )
        )
        sp = np.sqrt(
            np.divide(
                np.maximum(self.pp, 0),
                self.weight,
                out=np.zeros(2),
                where=self.weight > 0,
            )
        )
        defined = (self.weight >= 1e-8) & (sy > 1e-8) & (sp > 1e-8)
        covariance = np.divide(
            self.yp, self.weight, out=np.zeros(2), where=self.weight > 0
        )
        rho = np.divide(covariance, sy * sp, out=np.zeros(2), where=defined)
        rho = np.clip(rho, -1, 1)
        return {
            "wp_t0": float(rho[0]),
            "wp_t1": float(rho[1]),
            "wp": float(rho.mean()),
            "rows": self.rows,
            "undefined_targets": [
                name for name, ok in zip(TARGET_NAMES, defined) if not ok
            ],
        }


def global_weighted_pearson(
    targets, predictions, need_prediction, is_scored=None
) -> dict:
    metric = GlobalWeightedPearson()
    metric.update(targets, predictions, need_prediction, is_scored)
    return metric.result()

