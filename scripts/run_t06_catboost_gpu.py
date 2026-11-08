"""CLI for the fail-closed T06 CatBoost GPU experiment."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.research_t06_catboost_gpu import main  # noqa: E402


if __name__ == "__main__":
    main()
