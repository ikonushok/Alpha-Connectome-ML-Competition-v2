import hashlib

import numpy as np
import torch

from alpha_connectome.research_t01_legacy import LegacyGRU, LegacyMinGRU, T168, mg14_dag, weighted_mse
from alpha_connectome.research_t01_refit_runner import batch_orders


def _parameter_sha(model):
    return hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()


def test_legacy_models_reproduce_pinned_constructor_and_shape():
    assert _parameter_sha(LegacyGRU(17)) == "376184554e6d55fc59fe427f64da9ee379d22f04f3121b1b501e8b8068dca89b"
    model = LegacyMinGRU(17)
    assert sum(p.numel() for p in model.parameters()) == 24002
    y, state = model.forward_chunk(torch.zeros(2, 7, 112, dtype=torch.float32))
    assert y.shape == (2, 7, 2) and len(state) == 2


def test_weighted_loss_excludes_first_99_but_keeps_graph():
    p = torch.ones(1, 128, 2, requires_grad=True)
    y = torch.zeros_like(p)
    loss = weighted_mse(p, y, np.ones(2, np.float32), first_step=0)
    assert float(loss.detach()) == 0.0
    loss.backward()
    assert p.grad is not None


def test_t168_is_causal_resets_and_has_exact_first_row():
    frozen = {"windows": [16, 512], "anchors": list(range(8)),
              "mean": [0.0] * 8, "std": [1.0] * 8}
    raw = np.zeros((4, 112), np.float32); raw[1:, 0] = 1
    transform = T168(frozen)
    full = transform.transform(raw)
    assert full.shape == (4, 168) and full.dtype == np.float32
    assert np.all(full[0, 112:] == 0)
    changed = raw.copy(); changed[3, 0] = 999
    np.testing.assert_array_equal(T168(frozen).transform(changed)[:3], full[:3])
    np.testing.assert_array_equal(T168(frozen).transform(raw), full)


def test_mg14_dag_preserves_shape_dtype_and_target_specific_graph():
    leaves = [np.full((5, 2), i / 10, np.float32) for i in range(8)]
    result = mg14_dag(leaves)
    assert result.shape == (5, 2) and result.dtype == np.float32
    assert np.isfinite(result).all() and not np.array_equal(result[:, 0], result[:, 1])


def test_two_pinned_batch_orders_are_complete_and_distinct():
    first, second = batch_orders(2026102401), batch_orders(2026102402)
    expected = list(range(0, 8192, 16))
    assert all(sorted(epoch) == expected for epoch in first + second)
    assert first[0][:5] == [2976, 1392, 6992, 5744, 3632]
    assert second[0][:5] == [7984, 2256, 2608, 7696, 3552]
    assert first != second
