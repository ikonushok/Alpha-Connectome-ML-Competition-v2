"""Pytest bootstrap for the project research environment."""

import os
import shutil
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYTEST_BASETEMP = _REPO_ROOT / ".venv" / "test-tmp"


if os.name == "nt":
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        pass


def pytest_unconfigure(config):
    """Remove only the repository's dedicated pytest temporary directory."""
    configured = getattr(config.option, "basetemp", None)
    if configured is None:
        return
    basetemp = Path(configured).resolve()
    is_project_temp = basetemp == _PYTEST_BASETEMP.resolve()
    is_legacy_temp = (
        basetemp.parent == _REPO_ROOT and basetemp.name.startswith(".pytest_tmp")
    )
    if (is_project_temp or is_legacy_temp) and basetemp.is_dir():
        shutil.rmtree(basetemp)
