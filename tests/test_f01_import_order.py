from __future__ import annotations

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def _probe(source: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", source],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )


def test_f01_runner_bootstraps_torch_before_pyarrow_dlls() -> None:
    control = _probe(
        "import sys; sys.path.insert(0, 'src'); "
        "import torch; import alpha_connectome.f01_runner; "
        "assert torch.cuda.is_available()"
    )
    assert control.returncode == 0, control.stderr

    actual = _probe(
        "import sys; sys.path.insert(0, 'src'); "
        "import alpha_connectome.f01_runner; import torch; "
        "assert torch.cuda.is_available()"
    )
    assert actual.returncode == 0, actual.stderr
