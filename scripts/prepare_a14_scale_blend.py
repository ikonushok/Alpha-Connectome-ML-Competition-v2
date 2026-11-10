from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("inspect", "freeze", "preflight", "authorize",
                                          "route-moments", "selection", "exact-replay"))
    parser.add_argument("--user-command")
    args = parser.parse_args()
    # On Windows Torch must initialize before the module graph can import
    # PyArrow; otherwise c10.dll may fail with WinError 1114.
    if args.stage in ("route-moments", "exact-replay"):
        import torch  # noqa: F401
    from alpha_connectome import research_a14_scale_blend as experiment

    if args.stage == "inspect":
        result = experiment.inspect_sources()
        result = {"status": "inspected", "meta_sequences": len(result["meta"]),
                  "route_counts_by_fold": result["route_counts_by_fold"]}
    elif args.stage == "freeze":
        result = experiment.freeze()
    elif args.stage == "preflight":
        result = experiment.preflight()
    elif args.stage == "authorize":
        result = experiment.authorize(args.user_command)
    elif args.stage == "route-moments":
        result = experiment.run_route_moments()
    elif args.stage == "selection":
        result = experiment.run_selection()
    else:
        result = experiment.run_exact_replay()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
