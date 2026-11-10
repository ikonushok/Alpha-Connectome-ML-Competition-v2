import tomllib

import numpy as np
import pytest

from alpha_connectome import research_t05_gpu as module


def test_gpu_recipe_is_fixed_and_has_no_cpu_fallback():
    config = tomllib.loads(module.CONFIG.read_text(encoding="utf-8"))
    recipe, params = module._catboost_recipe(config, 2)
    assert params["task_type"] == "GPU"
    assert params["devices"] == "0"
    assert recipe["iterations"] == 300
    assert params["use_best_model"] is False


def test_gpu_recipe_rejects_cpu():
    config = tomllib.loads(module.CONFIG.read_text(encoding="utf-8"))
    config["catboost"]["task_type"] = "CPU"
    with pytest.raises(ValueError, match="GPU-only"):
        module._catboost_recipe(config, 2)


def test_predict_pair_requires_two_finite_columns(monkeypatch):
    calls = []
    def fake(model, values, *, threads, batch_rows):
        calls.append((model, threads, batch_rows))
        return np.full(len(values), float(model), dtype=np.float32)
    monkeypatch.setattr(module, "_gpu_predict_model", fake)
    result = module._predict_pair([1, 2], np.zeros((3, 4), np.float32), 2, 64)
    np.testing.assert_array_equal(result, [[1, 2], [1, 2], [1, 2]])
    assert calls == [(1, 2, 64), (2, 2, 64)]


def test_code_bindings_cover_runner_and_scorer():
    bindings = module._code_bindings(module.ROOT)
    assert "src/alpha_connectome/research_t05_gpu.py" in bindings
    assert "src/alpha_connectome/metric.py" in bindings
    assert all(len(value) == 64 for value in bindings.values())
