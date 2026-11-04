from pathlib import Path

import numpy as np
import pytest

from alpha_connectome.submission import validate_prediction


ROOT = Path(__file__).resolve().parents[1]


def test_final_builder_is_locked_to_platform_proven_legacy_finish_build() -> None:
    source = (ROOT / "scripts/build_submission.py").read_text(encoding="utf-8")
    assert "from alpha_connectome.submission_artifacts import finish_build" in source
    assert "LEGACY_BUILDER_SHA256" in source
    assert "LEGACY_RUNTIME_SHA256" in source
    assert "package must use the exact platform-proven legacy runtime" in source
    assert "from alpha_connectome.submission import build_submission" not in source


def test_prediction_contract() -> None:
    assert validate_prediction(None, False) is None
    np.testing.assert_array_equal(
        validate_prediction([0.25, -0.5], True),
        np.array([0.25, -0.5], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="None"):
        validate_prediction(None, True)
    with pytest.raises(ValueError, match="clipped"):
        validate_prediction([3.0, 0.0], True)
