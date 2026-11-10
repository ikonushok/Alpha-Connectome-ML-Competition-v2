from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("inspect", "freeze", "authorize", "score"))
    parser.add_argument("--user-command")
    args = parser.parse_args()
    from alpha_connectome import research_a14_scale_blend_u512 as experiment

    if args.stage == "inspect":
        value = experiment.inspect()
        result = {"status": "inspected", "meta_delta": value["meta_delta"],
                  "u512_sequences": len(value["membership"])}
    elif args.stage == "freeze":
        result = experiment.freeze()
    elif args.stage == "authorize":
        if not args.user_command:
            parser.error("--user-command is required")
        result = experiment.authorize(args.user_command)
    else:
        result = experiment.score()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
