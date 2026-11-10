"""Load machine-local dataset paths without hard-coding them in research code."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "paths.local.toml"


@dataclass(frozen=True)
class DataPaths:
    root: Path
    train: Path
    valid: Path
    valid_mask: Path


def load_data_paths(config_path: str | Path | None = None) -> DataPaths:
    config = Path(config_path or DEFAULT_CONFIG).resolve()
    if not config.is_file():
        raise FileNotFoundError(
            f"data path config not found: {config}; copy configs/paths.example.toml "
            "to configs/paths.local.toml"
        )
    with config.open("rb") as stream:
        payload = tomllib.load(stream)
    value = payload.get("data", {}).get("root")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{config}: [data].root must be a nonempty string")
    root = Path(value).expanduser()
    if not root.is_absolute():
        root = config.parent / root
    root = root.resolve()
    return DataPaths(
        root=root,
        train=root / "train.parquet",
        valid=root / "valid.parquet",
        valid_mask=root / "valid_mask.parquet",
    )

