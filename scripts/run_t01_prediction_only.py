"""CLI for the separately authorized T01 prediction-only replay."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS"):
    os.environ[name] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome import research_t01_prediction_only as t01  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect")
    runtime = commands.add_parser("bind-mg14-runtime")
    runtime.add_argument("--image-name", required=True)
    runtime.add_argument("--image-id", required=True)
    runtime.add_argument("--python-version", required=True)
    runtime.add_argument("--numpy-version", required=True)
    runtime.add_argument("--pyarrow-version", required=True)
    runtime.add_argument("--platform-string", required=True)
    runtime.add_argument("--machine", required=True)
    parity = commands.add_parser("parity-a16")
    parity.add_argument("--data-path", type=Path)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--legacy-package", type=Path, default=t01.LEGACY_PACKAGE)
    preflight = commands.add_parser("preflight")
    preflight.add_argument("--data-path", type=Path)
    preflight.add_argument("--legacy-package", type=Path, default=t01.LEGACY_PACKAGE)
    mg14 = commands.add_parser("generate-mg14")
    mg14.add_argument("--role", choices=("selection", "evaluation", "all"), default="all")
    mg14.add_argument("--data-path", type=Path)
    mg14.add_argument("--legacy-package", type=Path, default=t01.LEGACY_PACKAGE)
    a16 = commands.add_parser("generate-a16")
    a16.add_argument("--role", choices=("selection", "evaluation", "all"), default="all")
    a16.add_argument("--data-path", type=Path)
    commands.add_parser("seal")
    args = parser.parse_args()

    if args.command == "inspect":
        result = t01.inspect()
    elif args.command == "bind-mg14-runtime":
        result = t01.bind_mg14_runtime(
            image_name=args.image_name, image_id=args.image_id,
            python_version=args.python_version, numpy_version=args.numpy_version,
            pyarrow_version=args.pyarrow_version, platform_string=args.platform_string,
            machine=args.machine,
        )
    elif args.command == "parity-a16":
        result = t01.run_a16_sample_parity(data_path=args.data_path)
    elif args.command == "freeze":
        result = t01.freeze_protocol(legacy_package=args.legacy_package)
    elif args.command == "preflight":
        result = t01.preflight(data_path=args.data_path, legacy_package=args.legacy_package)
    elif args.command == "generate-mg14":
        result = t01.generate_mg14(args.role, data_path=args.data_path,
                                   legacy_package=args.legacy_package)
    elif args.command == "generate-a16":
        result = t01.generate_a16(args.role, data_path=args.data_path)
    elif args.command == "seal":
        result = t01.seal()
    else:  # pragma: no cover
        raise AssertionError(args.command)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
