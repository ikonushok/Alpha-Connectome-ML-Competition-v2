from pathlib import Path

import numpy as np
import pytest

from alpha_connectome import research_h2_t1_hidden_head_u512 as u512


def test_protocol_keeps_permanent_exact_u512_closed():
    protocol = u512.verify_protocol()
    implementation = u512.verify_implementation(protocol)
    assert protocol["comparison"]["membership"] == "exact ordered U512"
    assert protocol["comparison"]["membership_sha256"] == u512.U512_SHA
    assert protocol["comparison"]["sequence_count"] == 512
    assert not any(protocol["permissions"].values())
    assert implementation["status"] == "implemented_evaluation_closed"
    assert not any(implementation["permissions"].values())


def test_cli_has_one_evaluation_action_and_no_fit_action():
    source = (u512.ROOT / "scripts/run_h2_t1_hidden_head_u512.py").read_text()
    choices = source.split("choices=", 1)[1].split(")", 1)[0]
    assert "score-u512" in choices
    assert "fit" not in choices
    assert "Screen" not in choices


def test_authorization_fails_before_output_or_runtime(monkeypatch, tmp_path):
    monkeypatch.setattr(u512, "OUTPUT", tmp_path / "must-not-exist")
    monkeypatch.setattr(u512, "_load_fast_runtime",
                        lambda: pytest.fail("runtime loaded before authorization"))
    with pytest.raises(PermissionError):
        u512.run_evaluation(None)
    with pytest.raises((PermissionError, FileNotFoundError)):
        u512.run_evaluation(Path("missing-u512-authorization.json"))
    assert not u512.OUTPUT.exists()


def test_raw_digest_is_order_and_bit_sensitive():
    import hashlib

    first, second = hashlib.sha256(), hashlib.sha256()
    value = np.asarray([[0.0, -0.0], [1.0, 2.0]], np.float32)
    u512._raw_digest_update(first, value)
    u512._raw_digest_update(second, value[:, ::-1])
    assert first.hexdigest() != second.hexdigest()


def test_frozen_h2_model_has_only_t1_head():
    model = u512._load_model()
    assert set(model) == {"coefficients", "intercept", "active"}
    assert model["coefficients"].shape == (195,)
    assert model["active"].sum() == 195

