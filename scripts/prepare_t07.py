"""Check the T07 draft without fit, inference, scoring or external data access."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.research_t07 import main  # noqa: E402

if __name__ == "__main__":
    main()
