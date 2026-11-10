from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from alpha_connectome.f03_runtime_benchmark import (
    F03CudaPredictor, RECIPE, SEQUENCE_LENGTH, _required_authorization,
    inspect_execution_candidate, inspect_recipe,
    require_authorization,
)
from alpha_connectome.features import FEATURE_NAMES
from alpha_connectome.research import canonical_hash


def test_runner_bootstraps_torch_before_pyarrow_dlls() -> None:
    probe = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys; sys.path.insert(0, 'src'); "
                "import alpha_connectome.f03_runtime_benchmark; "
                "import torch; assert torch.cuda.is_available()"
            ),
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr


def test_predict_components_converts_a14_layout_for_f02_joint(monkeypatch) -> None:
    rows = SEQUENCE_LENGTH

    class Gate:
        @staticmethod
        def route(_values):
            return 0

    class SequenceModel:
        @staticmethod
        def forward_chunk(values):
            return torch.zeros((1, values.shape[1], 2)), None

        @staticmethod
        def predict_tensor(values):
            return torch.zeros((len(values), 2))

    predictor = F03CudaPredictor.__new__(F03CudaPredictor)
    predictor.device = torch.device("cpu")
    zeros = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    ones = np.ones(len(FEATURE_NAMES), dtype=np.float32)
    predictor.new_scaler = (zeros, ones)
    predictor.new_models = {}
    predictor.f02_weights = torch.zeros((2, 4), dtype=torch.float32)
    predictor.control = SimpleNamespace(
        x0_scaler=(zeros, ones),
        x1_scaler=(zeros, ones),
        gate=Gate(),
        scale_models={},
        a14_weights=torch.zeros((2, 3), dtype=torch.float32),
        a11_global=SequenceModel(),
        a11_specialists=[SequenceModel()],
        a11_linear=SequenceModel(),
        a16_weights=torch.zeros(2, dtype=torch.float32),
    )
    predictor._scale_predictions = lambda *_args: (
        torch.zeros((rows, 2)), torch.zeros((rows, 2))
    )
    predictor._a14_sources = lambda *_args: torch.zeros((rows, 2, 3))

    import alpha_connectome.research as research
    import alpha_connectome.research_t01_gpu as research_t01_gpu
    monkeypatch.setattr(research, "expanded_features", lambda values, _name: values)
    monkeypatch.setattr(
        research_t01_gpu,
        "_residual_features",
        lambda *_args: np.zeros((rows, 118), dtype=np.float32),
    )

    route, outputs = predictor.predict_components(
        np.zeros((rows, len(FEATURE_NAMES)), dtype=np.float32)
    )
    assert route == 0
    assert [output.shape for output in outputs] == [(rows, 2)] * 3


def test_runtime_freeze_is_closed_and_route_balanced() -> None:
    recipe = json.loads(Path(RECIPE).read_text(encoding="utf-8"))
    payload = dict(recipe); digest = payload.pop("payload_sha256")
    assert digest == canonical_hash(payload)
    assert recipe["run_permission"] is False
    assert recipe["data_access_permission"] is False
    assert recipe["scoring_permission"] is False
    assert recipe["u512_permission"] is False
    assert sorted(recipe["benchmark_membership"]["expected_routes"]) == [0, 0, 1, 1, 2, 2, 3, 3]
    assert inspect_recipe(verify_files=False)["status"] == "PASS"


def test_runtime_reader_contract_excludes_targets_and_u512() -> None:
    recipe = json.loads(Path(RECIPE).read_text(encoding="utf-8"))
    assert recipe["data_source"]["columns"] == [
        "seq_ix", "step_in_seq", "need_prediction", "FEATURE_NAMES"
    ]
    assert recipe["data_source"]["targets_read"] is False
    assert recipe["data_source"]["is_scored_read"] is False
    assert all("u512" not in item["path"].lower() for item in recipe["bindings"].values())


def test_authorization_cannot_be_inferred_from_freeze_or_preflight() -> None:
    candidate = inspect_execution_candidate(verify_files=False)
    with pytest.raises(PermissionError):
        require_authorization(_required_authorization(candidate), candidate)
