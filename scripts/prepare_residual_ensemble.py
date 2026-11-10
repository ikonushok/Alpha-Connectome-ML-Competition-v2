from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "register", "preflight", "meta-replay", "meta-selection", "u512", "publish"),
                        nargs="?", default="prepare")
    stage = parser.parse_args().stage
    # PyTorch must load before the module's PyArrow dependency on Windows.
    if stage in ("meta-replay", "meta-selection", "u512"):
        import torch  # noqa: F401
    from alpha_connectome.research_residual_ensemble import (
        preflight, prepare, publish, register_planned_rows, run_meta_replay,
        run_meta_selection, run_u512,
    )
    action = {"prepare": prepare, "register": register_planned_rows, "preflight": preflight,
              "meta-replay": run_meta_replay, "meta-selection": run_meta_selection,
              "u512": run_u512, "publish": publish}[stage]
    print(json.dumps(action(), ensure_ascii=False, indent=2, allow_nan=False))
