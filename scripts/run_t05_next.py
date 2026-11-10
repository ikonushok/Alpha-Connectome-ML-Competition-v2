"""T05-next isolated GPU inference/contrast stages; inspect is read-only."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alpha_connectome.research_t05_next import main  # noqa: E402

if __name__ == "__main__":
    main()
