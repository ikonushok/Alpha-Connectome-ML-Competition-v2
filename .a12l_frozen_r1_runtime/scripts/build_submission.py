"""Finalize a submission only through the platform-proven legacy builder."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
LEGACY_ROOT = Path(r"C:\Users\Ilya\PycharmProjects\Alpha-Connectome-ML-Competition")
LEGACY_SRC = LEGACY_ROOT / "src"
LEGACY_BUILDER = LEGACY_SRC / "alpha_connectome/submission_artifacts.py"
LEGACY_RUNTIME = LEGACY_SRC / "alpha_connectome/native_runtime.py"
LEGACY_BUILDER_SHA256 = "ace3d384b56bc15ad3735033bc09eec1d1c327af30a57f025a3dca84cf37fdf9"
LEGACY_RUNTIME_SHA256 = "6b1433ecc0748cba541380ce64ff843b6cb0baaaec080132010f9c2e6386d1cf"
RUNTIME_IMAGE = "alpha-ct20-h96x2-validation:20261027"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inside_repo(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT.resolve()):
        raise ValueError(f"path must stay inside this repository: {resolved}")
    return resolved


def finish(package: Path, archive: Path, controls: list[Path]) -> dict:
    package = _inside_repo(package)
    archive = _inside_repo(archive)
    controls = [_inside_repo(path) for path in controls]
    submissions = (ROOT / "artifacts/submissions").resolve()
    if not archive.is_relative_to(submissions):
        raise ValueError("final ZIP must be inside artifacts/submissions")
    if archive.exists():
        raise FileExistsError(f"refusing to overwrite final ZIP: {archive}")
    if not package.is_dir() or package.parent.name == "submissions":
        raise ValueError("use a dedicated evidence directory with a package/ child")
    for required in ("solution.py", "native_runtime.py", "native_runtime.json", "BUILD.json"):
        if not (package / required).is_file():
            raise FileNotFoundError(package / required)
    if not controls or any(not path.is_file() for path in controls):
        raise ValueError("at least one frozen raw callback control is required")
    if _sha256(LEGACY_BUILDER) != LEGACY_BUILDER_SHA256:
        raise ValueError("platform-proven legacy finish_build changed")
    if _sha256(LEGACY_RUNTIME) != LEGACY_RUNTIME_SHA256:
        raise ValueError("platform-proven legacy runtime changed")
    if _sha256(package / "native_runtime.py") != LEGACY_RUNTIME_SHA256:
        raise ValueError("package must use the exact platform-proven legacy runtime")

    sys.path.insert(0, str(LEGACY_SRC))
    from alpha_connectome.submission_artifacts import finish_build  # noqa: PLC0415

    result = finish_build(
        package,
        archive,
        controls,
        runtime_image=RUNTIME_IMAGE,
        windows=False,
    )
    if result.get("smoke", {}).get("status") != "passed":
        raise RuntimeError("legacy builder did not pass extracted-ZIP smoke")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control", type=Path, action="append", required=True)
    args = parser.parse_args()
    result = finish(args.source, args.output, args.control)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
