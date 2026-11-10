"""Freeze exact callback expectations for a package on an existing raw control."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_IMAGE = "alpha-ct20-h96x2-validation:20261027"


RUNNER = r'''
import sys, types
from types import SimpleNamespace as Point
import numpy as np

utils=types.ModuleType("utils");utils.DataPoint=Point;sys.modules["utils"]=utils
sys.path.insert(0,"/package")
from solution import PredictionModel

saved=np.load("/source/control.npz",allow_pickle=False)
if set(saved.files)!={"inputs","need","expected"}:
    raise ValueError("control inventory must be inputs/need/expected")
inputs=saved["inputs"];need=saved["need"]
if inputs.ndim!=2 or inputs.shape[1]!=112 or inputs.dtype!=np.float32:
    raise ValueError("control inputs must be float32 [rows,112]")
if need.shape!=(len(inputs),) or need.dtype!=np.bool_:
    raise ValueError("control need must be bool [rows]")
model=PredictionModel();values=[]
try:
    for step,row in enumerate(inputs):
        value=model.predict(Point(seq_ix=501,step_in_seq=step,
            need_prediction=bool(need[step]),state=row))
        if value is not None: values.append(np.asarray(value,dtype=np.float32).copy())
finally:model.close()
expected=np.stack(values).astype(np.float32,copy=False)
np.savez_compressed("/output/control.npz",inputs=inputs,need=need,expected=expected)
'''


def _inside_repo(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(ROOT.resolve()):
        raise ValueError(f"path must stay inside this repository: {resolved}")
    return resolved


def freeze(package: Path, source: Path, output: Path) -> None:
    package = _inside_repo(package)
    source = _inside_repo(source)
    output = _inside_repo(output)
    if not package.is_dir() or not source.is_file():
        raise FileNotFoundError("package and source control are required")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.parent / "control.npz"
    if temporary.exists() or temporary == output:
        raise FileExistsError(temporary)
    command = [
        "docker", "run", "--rm", "--network", "none", "--cpus", "1",
        "--mount", f"type=bind,source={package},target=/package,readonly",
        "--mount", f"type=bind,source={source},target=/source/control.npz,readonly",
        "--mount", f"type=bind,source={output.parent},target=/output",
        "--entrypoint", "python3", RUNTIME_IMAGE, "-c", RUNNER,
    ]
    completed = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, check=False, timeout=120,
    )
    if completed.returncode:
        raise RuntimeError(completed.stdout + completed.stderr)
    temporary.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.package, args.source, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
