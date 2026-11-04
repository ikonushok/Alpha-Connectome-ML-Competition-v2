"""Read-only submission inspection and callback helpers."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path, PurePosixPath
import stat
import sys
import tempfile
import types
import zipfile

import numpy as np


@dataclass(slots=True)
class DataPoint:
    seq_ix: int
    step_in_seq: int
    need_prediction: bool
    state: np.ndarray


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_archive(path: str | Path) -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    members: list[str] = []
    seen: set[str] = set()
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            member = PurePosixPath(info.filename)
            if member.is_absolute() or ".." in member.parts or not member.parts:
                raise ValueError(f"unsafe archive member: {info.filename}")
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"archive symlink is not allowed: {info.filename}")
            normalized = member.as_posix()
            folded = normalized.casefold()
            if folded in seen:
                raise ValueError(f"duplicate case-insensitive archive path: {normalized}")
            seen.add(folded)
            members.append(normalized)
    if "solution.py" not in members:
        raise ValueError("solution.py is not at the ZIP root")
    return {
        "archive": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "members": members,
    }


def _extract_archive(path: Path, destination: Path) -> None:
    inspect_archive(path)
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if not info.is_dir():
                archive.extract(info, destination)


@contextmanager
def loaded_prediction_model(candidate: str | Path):
    """Load PredictionModel from a directory or ZIP and close it on exit."""
    candidate = Path(candidate).resolve()
    temporary: tempfile.TemporaryDirectory[str] | None = None
    if candidate.is_file():
        temporary = tempfile.TemporaryDirectory(prefix="alpha_submission_")
        root = Path(temporary.name)
        _extract_archive(candidate, root)
    elif candidate.is_dir():
        root = candidate
        if not (root / "solution.py").is_file():
            raise ValueError("solution.py must exist at the package root")
    else:
        raise FileNotFoundError(candidate)

    module_name = f"_alpha_submission_{uuid.uuid4().hex}"
    utils_module = types.ModuleType("utils")
    utils_module.DataPoint = DataPoint
    sentinel = object()
    previous_utils = sys.modules.get("utils", sentinel)
    sys.modules["utils"] = utils_module
    sys.path.insert(0, str(root))
    model = None
    try:
        spec = importlib.util.spec_from_file_location(module_name, root / "solution.py")
        if spec is None or spec.loader is None:
            raise ImportError("cannot create an import spec for solution.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        model_class = getattr(module, "PredictionModel", None)
        if not isinstance(model_class, type):
            raise TypeError("solution.py must define class PredictionModel")
        model = model_class()
        predict = getattr(model, "predict", None)
        if not callable(predict):
            raise TypeError("PredictionModel must define predict(data_point)")
        yield model
    finally:
        if model is not None:
            close = getattr(model, "close", None)
            if callable(close):
                close()
        sys.modules.pop(module_name, None)
        if previous_utils is sentinel:
            sys.modules.pop("utils", None)
        else:
            sys.modules["utils"] = previous_utils
        try:
            sys.path.remove(str(root))
        except ValueError:
            pass
        if temporary is not None:
            temporary.cleanup()


def validate_prediction(value, need_prediction: bool) -> np.ndarray | None:
    if not need_prediction:
        if value is not None:
            raise ValueError("predict must return None when need_prediction is false")
        return None
    if value is None:
        raise ValueError("predict returned None when a prediction was required")
    prediction = np.asarray(value, dtype=np.float32)
    if prediction.shape != (2,):
        raise ValueError(f"prediction must have shape (2,), got {prediction.shape}")
    if not np.isfinite(prediction).all():
        raise ValueError("prediction contains NaN or Inf")
    if np.any(prediction < -2) or np.any(prediction > 2):
        raise ValueError("final predictions must be clipped to [-2, 2]")
    return prediction
