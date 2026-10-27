"""Validate the external Parquet files without reading their data pages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.data import inspect_parquet  # noqa: E402
from alpha_connectome.paths import load_data_paths  # noqa: E402


EXPECTED = {
    "train": {"bytes": 29_240_219_011, "rows": 212_140_000, "row_groups": 10_607},
    "valid": {"bytes": 5_615_509_128, "rows": 37_460_000, "row_groups": 1_873},
    "valid_mask": {"bytes": 91_972_846, "rows": 37_460_000, "row_groups": 1_873},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paths",
        type=Path,
        default=ROOT / "configs" / "paths.local.toml",
        help="TOML file containing [data].root",
    )
    args = parser.parse_args()
    paths = load_data_paths(args.paths)
    results = {}
    for role in ("train", "valid", "valid_mask"):
        path = getattr(paths, role)
        actual = inspect_parquet(path, role)
        for field, expected in EXPECTED[role].items():
            if actual[field] != expected:
                raise ValueError(
                    f"{role}: {field}={actual[field]!r}, expected {expected!r}"
                )
        results[role] = actual
    if results["valid"]["rows"] != results["valid_mask"]["rows"]:
        raise ValueError("valid and valid_mask row counts differ")
    print(json.dumps({"status": "ok", "datasets": results}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

