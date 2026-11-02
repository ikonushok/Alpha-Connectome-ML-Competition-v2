"""Rescore frozen P1--P4/R4 historical models on exact ordered U512.

This runner never fits a model.  It authenticates saved selections, reproduces
one historical evaluation sequence for every loaded base predictor, and only
then evaluates the same fixed predictor on U512.  Derived blends/meta models
are evaluated from the same per-sequence base predictions.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import lightgbm  # noqa: F401  # Preserve the historical Windows DLL load order.
import numpy as np
import pyarrow.parquet as pq
import torch

from alpha_connectome.data import SEQUENCE_LENGTH, WARMUP_STEPS, footer_sha256, validate_schema
from alpha_connectome.features import FEATURE_NAMES, TARGET_NAMES
from alpha_connectome.metric import GlobalWeightedPearson
from alpha_connectome.paths import load_data_paths
from alpha_connectome.research import MOMENT_NAMES, canonical_hash, expanded_features, file_hash
from alpha_connectome.research_meta import load_meta
from alpha_connectome.research_regimes import load_regimes
from alpha_connectome.research_ridge import RidgeModel
from alpha_connectome.research_neural import configure_runtime

import research_ablation as ablation
import research_catalogue as catalogue
import research_followup as followup
import research_r4 as r4
import research_wave as wave

EVIDENCE = ROOT / "artifacts/runs/research_20261101"
U512 = ROOT / "configs/universal_compare_u512.json"
FREEZE = ROOT / "configs/universal_compare_u512.history.freeze.json"
OUTPUT = ROOT / "artifacts/runs/universal_compare_u512_history_20261102"
SOURCE_INDEX = EVIDENCE / "source_index.json"

P1_BASE = {
    "W1-R0": "X0", "W1-R1": "X1", "W1-LGB": "X1",
    "W1-MLP": "X0", "W1-GRU": "X0", "W1-TCN": "X0",
}
P1_EXT = {
    "F10-RFF256": "X1", "W2-ESN128": "X0", "W2-LINRES128": "X0",
    "W2-KALMAN32": "X0", "F11-GROUPS": "X0", "W2-DSSM": "X0",
    "F07-ATTN128-W256-v1": "X0",
}
P2_BASE = {
    "P2-R0": "X0", "P2-R1": "X1", "P2-MLP-S17": "X0",
    "P2-GRU-S17": "X0", "P2-TCN-S17": "X0", "P2-SSM-S17": "X0",
    "P2-ATTENTION-S17": "X0", "P2-GROUPS-S17": "X0", "P2-LGB": "X1",
}
P3_BASE = {"P3-R1": "X1", "P3-LGB": "X1", "P3-GRU-S17": "X0", "P3-GRU-S19": "X0"}
P4_BASE = {key: "X0" for key in ablation.RECIPES}
R4_BASE = {key: value["representation"] for key, value in r4.RECIPES.items()}
REPRESENTATIONS = (P1_BASE | P1_EXT | P2_BASE | P3_BASE | P4_BASE | R4_BASE
                   | {"Q-PREFIX4": "X1"})

STAGES = ("p1", "p2", "p3", "p4", "r4")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checked(path: Path, digest: str) -> Path:
    if file_hash(path) != digest:
        raise ValueError(f"historical artifact changed: {path.relative_to(ROOT)}")
    return path


def close_predictors(predictors: dict) -> None:
    for predictor in predictors.values():
        close = getattr(predictor, "close", None)
        if callable(close):
            close()


def close_writers(writers: dict) -> None:
    for writer in list(writers.values()):
        writer.flush()
        memory_map = getattr(writer, "_mmap", None)
        if memory_map is not None:
            memory_map.close()
    writers.clear()


def load_neural(module, model_dir: Path, checkpoint: str, seed: int = 17, **kwargs):
    configure_runtime("cuda:0")
    model = module.build_model(seed=seed, **kwargs)
    state = torch.load(model_dir / checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state"])
    model.to("cuda:0").eval()
    return module.make_predictor(model, device="cuda:0")


def load_p1_base(recipe: str):
    selected = read_json(EVIDENCE / f"P1/selections/{recipe}.json")
    for name, digest in selected["artifacts"].items():
        checked(EVIDENCE / name, digest)
    choice = selected["selection"]
    model_dir = EVIDENCE / choice["model_dir"]
    module = wave._module(recipe)
    if recipe in ("W1-R0", "W1-R1"):
        predictor = module.load_ridge(model_dir).predict_sequence
    elif recipe == "W1-LGB":
        predictor = module.load_lgb(model_dir).predict_sequence
    else:
        predictor = load_neural(module, model_dir, choice["choice"]["checkpoint"])
    return predictor, EVIDENCE / choice["attempt_dir"] / "compare"


def load_p1_extension(recipe: str):
    selected = read_json(EVIDENCE / f"P1_extensions/selections/{recipe}.json")
    for name, digest in selected["artifacts"].items():
        checked(EVIDENCE / name, digest)
    model_dir = EVIDENCE / selected["model_dir"]
    module = catalogue.module_for(recipe)
    if recipe in catalogue.NEURAL:
        predictor = load_neural(module, model_dir, selected["choice"]["checkpoint"])
    elif recipe == "F10-RFF256":
        predictor = module.load_kernel(model_dir).predict_sequence
    elif recipe == "W2-KALMAN32":
        predictor = module.load_kalman(model_dir).predict_sequence
    else:
        with np.load(model_dir / "weights.npz", allow_pickle=False) as arrays:
            predictor = module.ReservoirModel.from_arrays(arrays).predict_sequence
    return predictor, EVIDENCE / selected["attempt_dir"] / "compare"


def raw_followup_selection(stage: str, recipe: str):
    selection = read_json(EVIDENCE / f"{stage}/selections/{recipe}.json")
    for name, digest in selection["artifacts"].items():
        checked(EVIDENCE / name, digest)
    model_dir = EVIDENCE / selection["model_dir"]
    entry = selection["entry"]
    family = entry["family"]
    if family in followup.NEURAL:
        predictor = load_neural(followup.module_for(family), model_dir,
                                selection["choice"]["checkpoint"], seed=entry["seed"])
    elif family == "lgb":
        predictor = followup.module_for("lgb").load_lgb(model_dir).predict_sequence
    else:
        with np.load(model_dir / "weights.npz", allow_pickle=False) as arrays:
            predictor = RidgeModel(entry["representation"], arrays["coefficients"], arrays["intercept"]).predict_sequence
    old_role = "confirm" if stage == "P3" else "compare"
    return predictor, EVIDENCE / selection["attempt_dir"] / old_role


def load_p4(recipe: str, evidence: Path):
    evidence.mkdir(parents=True, exist_ok=True)
    selected = read_json(EVIDENCE / f"P4/selections/{recipe}.json")
    checked(ROOT / selected["checkpoint"], selected["checkpoint_sha256"])
    module, model = ablation.module_and_model(recipe)
    state = torch.load(ROOT / selected["checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state"])
    model.to("cuda:0").eval()
    predictor = ablation.predictor_for(recipe, model, evidence)
    return predictor, EVIDENCE / f"P4/compare/{recipe}"


def load_r4(recipe: str, evidence: Path):
    evidence.mkdir(parents=True, exist_ok=True)
    selected = read_json(EVIDENCE / f"R4/selections/{recipe}.json")
    attempt = ROOT / selected["attempt_dir"]
    for name, digest in selected["artifact_sha256"].items():
        checked(attempt / name, digest)
    if recipe == r4.LGB:
        predictor = r4.module_for(recipe).load_lgb(attempt / "fit").predict_sequence
    else:
        module, model = r4.module_and_model(recipe)
        choice = selected["choice"]
        state = torch.load(attempt / "fit" / choice["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state"])
        model.to("cuda:0").eval()
        predictor = r4.predictor_for(recipe, model, evidence)
    return predictor, EVIDENCE / f"R4/compare/{recipe}"


class Source:
    def __init__(self):
        config = read_json(U512)
        self.ids = list(map(int, config["ordered_seq_ix"]))
        self.config = config
        path = load_data_paths().train
        census_document = read_json(SOURCE_INDEX)
        census = census_document["census"]
        observed = read_json(EVIDENCE / "P3/protocol.json")["source"]["observed"]
        if (path.stat().st_size != observed["bytes"] or footer_sha256(path) != observed["footer_sha256"]
                or canonical_hash(census) != observed["census_sha256"]):
            raise ValueError("train source fingerprint changed")
        self.path = path
        self.index = dict(census)
        self.parquet = pq.ParquetFile(path)
        validate_schema(self.parquet.schema_arrow, "train")
        self.scalers = {}
        for stage, root in {"p1": "P1", "p2": "P2", "p3": "P3", "p4": "P2", "r4": "P2"}.items():
            self.scalers[stage] = {}
            for representation in ("X0", "X1"):
                with np.load(EVIDENCE / f"{root}/scaler_{representation}.npz", allow_pickle=False) as values:
                    self.scalers[stage][representation] = (values["mean"].copy(), values["scale"].copy())

    def close(self):
        self.parquet.close()

    def sequence(self, seq_ix: int):
        table = self.parquet.read_row_group(self.index[str(seq_ix)] if str(seq_ix) in self.index else self.index[seq_ix], use_threads=False)
        keys = table["seq_ix"].to_numpy()
        steps = table["step_in_seq"].to_numpy()
        mask = table["need_prediction"].to_numpy()
        if (len(keys) != SEQUENCE_LENGTH or np.any(keys != seq_ix)
                or not np.array_equal(steps, np.arange(SEQUENCE_LENGTH))
                or not np.array_equal(mask, steps >= WARMUP_STEPS)):
            raise ValueError(f"invalid source sequence: {seq_ix}")
        raw = np.column_stack([table[name].to_numpy() for name in FEATURE_NAMES]).astype(np.float32)
        targets = np.column_stack([table[name].to_numpy() for name in TARGET_NAMES]).astype(np.float32)
        if not np.isfinite(raw).all() or not np.isfinite(targets[mask]).all():
            raise ValueError(f"nonfinite source sequence: {seq_ix}")
        return raw, targets, mask

    def features(self, raw: np.ndarray, stage: str):
        result = {}
        for representation in ("X0", "X1"):
            mean, scale = self.scalers[stage][representation]
            values = ((expanded_features(raw, representation) - mean) / scale).astype(np.float32, copy=False)
            if not np.isfinite(values).all():
                raise ValueError(f"nonfinite {stage}/{representation}")
            result[representation] = values
        return result


def blend(left: np.ndarray, right: np.ndarray, alpha=(0.5, 0.5)) -> np.ndarray:
    left = np.clip(np.asarray(left, np.float32), -2, 2)
    right = np.clip(np.asarray(right, np.float32), -2, 2)
    return np.clip(np.float32(alpha[0]) * left + np.float32(alpha[1]) * right,
                   -2, 2).astype(np.float32, copy=False)


def stage_predictors(stage: str, evidence: Path):
    predictors, old = {}, {}
    if stage == "p1":
        for name in P1_BASE:
            predictors[name], old[name] = load_p1_base(name)
        for name in P1_EXT:
            predictors[name], old[name] = load_p1_extension(name)
    elif stage in ("p2", "p3"):
        base = P2_BASE if stage == "p2" else P3_BASE
        for name in base:
            predictors[name], old[name] = raw_followup_selection(stage.upper(), name)
        if stage == "p2":
            predictors["Q-PREFIX4"] = load_regimes(EVIDENCE / "P2/regimes/Q-PREFIX4/fit").predict_sequence
            old["Q-PREFIX4"] = EVIDENCE / "P2/regimes/Q-PREFIX4/compare"
    elif stage == "p4":
        for name in P4_BASE:
            predictors[name], old[name] = load_p4(name, evidence / "parity" / name)
        for name in ("P2-LGB", "P2-GRU-S17"):
            predictors[name], old[name] = raw_followup_selection("P2", name)
    elif stage == "r4":
        for name in R4_BASE:
            predictors[name], old[name] = load_r4(name, evidence / "parity" / name)
        for name in ("P2-LGB", "P2-GRU-S17"):
            predictors[name], old[name] = raw_followup_selection("P2", name)
    return predictors, old


def derived(stage: str, base: dict, x: dict) -> dict:
    result = dict(base)
    if stage == "p1":
        blend_root = EVIDENCE / "blends/selections"
        for name in ("C0", "C1"):
            selection = read_json(blend_root / f"{name}.json")
            a, b = selection["base_order"]
            result[name] = blend(base[a], base[b], selection["alpha_float32"])
        for name in [*P1_BASE, *P1_EXT]:
            if name != "W1-GRU":
                result[f"{name}+W1-GRU-50/50"] = blend(base[name], base["W1-GRU"])
    elif stage == "p2":
        root = EVIDENCE / "P2/compositions/blends/selections"
        for name in ("C0-R1", "C1-R1", "C0-LGB", "C1-LGB"):
            selection = read_json(root / f"{name}.json")
            a, b = selection["base_ids"]
            alpha = selection["alpha"]
            result[name] = blend(base[a], base[b], alpha)
        ridge, gru = base["P2-R1"], base["P2-GRU-S17"]
        for name in ("C2-STACK", "C3-RESIDUAL"):
            model = load_meta(EVIDENCE / f"P2/compositions/meta/{name}/fit")
            result[name] = np.asarray(model.predict_sequence(x["X0"], ridge, gru), np.float32)
    elif stage == "p3":
        for name, pair in {
            "C0-LGB-S17": ("P3-LGB", "P3-GRU-S17"), "C0-LGB-S19": ("P3-LGB", "P3-GRU-S19"),
            "C0-R1-S17": ("P3-R1", "P3-GRU-S17"), "C0-R1-S19": ("P3-R1", "P3-GRU-S19"),
        }.items():
            result[name] = blend(base[pair[0]], base[pair[1]])
    elif stage == "p4":
        for name in P4_BASE:
            result[f"P2-LGB+{name}-50/50"] = blend(base["P2-LGB"], base[name])
        result.pop("P2-LGB")
        result.pop("P2-GRU-S17")
    elif stage == "r4":
        for name in R4_BASE:
            control = "P2-GRU-S17" if name == r4.LGB else "P2-LGB"
            result[f"{control}+{name}-50/50"] = blend(base[control], base[name])
        result.pop("P2-LGB")
        result.pop("P2-GRU-S17")
    return result


def metric_moments(targets, prediction, mask):
    metric = GlobalWeightedPearson()
    metric.update(targets, prediction, mask)
    return metric, np.stack([getattr(metric, name) for name in MOMENT_NAMES])


def parity_check(stage: str, source: Source, predictors: dict, old: dict) -> dict:
    protocol_stage = {"p4": "P4", "r4": "R4"}.get(stage, stage.upper())
    protocol = read_json(EVIDENCE / f"{protocol_stage}/protocol.json")
    role = "confirm" if stage == "p3" else "compare"
    seq_ix = int(protocol["memberships"][role][0])
    raw, _, _ = source.sequence(seq_ix)
    x = source.features(raw, stage)
    report = {}
    for name, predictor in predictors.items():
        prediction = np.asarray(predictor(x[REPRESENTATIONS.get(name, "X0")]), np.float32)
        saved = np.load(old[name] / "predictions.npy", mmap_mode="r")[0]
        difference = np.abs(prediction - saved)
        max_abs = float(np.max(difference))
        if not np.allclose(prediction, saved, atol=2e-5, rtol=2e-4):
            raise ValueError(f"historical parity failed: {stage}/{name}: max_abs={max_abs}")
        report[name] = {"seq_ix": seq_ix, "max_abs": max_abs,
                        "saved_predictions_sha256": file_hash(old[name] / "predictions.npy")}
    return report


def validate_freeze(stage: str) -> dict:
    config, freeze = read_json(U512), read_json(FREEZE)
    if (freeze.get("status") != "frozen" or freeze.get("run_permission") is not True
            or freeze.get("membership_sha256") != config["membership_sha256"]
            or stage not in freeze.get("stages", [])):
        raise ValueError("historical U512 freeze differs")
    for name, digest in freeze["code_sha256"].items():
        checked(ROOT / name, digest)
    for name, digest in freeze["artifact_sha256"].items():
        checked(ROOT / name, digest)
    return config


def run(stage: str) -> dict:
    config = validate_freeze(stage)
    output = OUTPUT / stage
    if output.exists():
        raise FileExistsError(f"refuse overwrite: {output}")
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    source, predictors, writers = None, {}, {}
    started = time.monotonic()
    try:
        source = Source()
        predictors, old = stage_predictors(stage, temporary)
        parity = parity_check(stage, source, predictors, old)
        write_json(temporary / "parity.json", parity)
        metrics, moments, rows = {}, {}, []
        names = None
        for index, seq_ix in enumerate(source.ids):
            raw, targets, mask = source.sequence(seq_ix)
            x = source.features(raw, stage)
            base = {}
            for name, predictor in predictors.items():
                representation = REPRESENTATIONS.get(name, "X0")
                value = np.asarray(predictor(x[representation]), np.float32)
                if value.shape != (SEQUENCE_LENGTH, 2) or not np.isfinite(value).all():
                    raise ValueError(f"invalid prediction: {stage}/{name}")
                base[name] = value
            predictions = derived(stage, base, x)
            if names is None:
                names = list(predictions)
                for name in names:
                    directory = temporary / name
                    directory.mkdir(parents=True)
                    writers[name] = np.lib.format.open_memmap(directory / "predictions.npy", mode="w+", dtype=np.float32,
                                                               shape=(len(source.ids), SEQUENCE_LENGTH, 2))
                    metrics[name], moments[name] = GlobalWeightedPearson(), []
            if list(predictions) != names:
                raise ValueError("prediction catalogue changed during run")
            current_rows = None
            for name, prediction in predictions.items():
                writers[name][index] = prediction
                metrics[name].update(targets, prediction, mask)
                _, packed = metric_moments(targets, prediction, mask)
                moments[name].append(packed)
                current_rows = int(mask.sum()) if current_rows is None else current_rows
            rows.append(current_rows)
            if (index + 1) % 16 == 0:
                print(json.dumps({"stage": stage, "sequences": index + 1, "total": len(source.ids)}), flush=True)
        result = {"schema": "universal_comparison_u512_history_v1", "stage": stage, "status": "complete",
                  "membership_sha256": config["membership_sha256"], "sequence_count": len(source.ids),
                  "processed_rows": config["processed_rows"], "scored_rows": config["scored_rows"],
                  "wall_seconds": time.monotonic() - started, "models": {}}
        control = read_json(
            ROOT / "artifacts/runs/universal_compare_u512_20261102/result.json"
        )["models"]["control_lgb_gru17"]["metrics"]
        for name in names:
            writer = writers.pop(name)
            close_writers({name: writer})
            directory = temporary / name
            score = metrics[name].result()
            if score["undefined_targets"] or score["rows"] != config["scored_rows"]:
                raise ValueError(f"incomplete score: {stage}/{name}")
            np.savez(directory / "moments.npz", seq_ix=np.asarray(source.ids, np.int64),
                     moments=np.stack(moments[name]), rows=np.asarray(rows, np.int64), names=np.asarray(MOMENT_NAMES))
            score.update(predictions_sha256=file_hash(directory / "predictions.npy"),
                         moments_sha256=file_hash(directory / "moments.npz"),
                         delta_mean_to_control=score["wp"] - control["wp"])
            write_json(directory / "metrics.json", score)
            result["models"][name] = score
        write_json(temporary / "result.json", result)
        output.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, output)
        return result
    except BaseException:
        close_writers(writers)
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    finally:
        close_writers(writers)
        close_predictors(predictors)
        if source is not None:
            source.close()


def inventory() -> dict:
    config = read_json(U512)
    ids = set(config["ordered_seq_ix"])
    overlaps = {}
    for stage in ("P1", "P1_extensions", "P2", "P3", "P4", "R4"):
        protocol = read_json(EVIDENCE / f"{stage}/protocol.json")
        overlaps[stage] = {role: len(ids & set(values)) for role, values in protocol["memberships"].items()}
    paths = [Path(__file__), ROOT / "tests/test_research_u512_history.py", U512,
             ROOT / "src/alpha_connectome/metric.py", ROOT / "src/alpha_connectome/features.py",
             ROOT / "src/alpha_connectome/data.py", ROOT / "scripts/research_wave.py",
             ROOT / "scripts/research_catalogue.py", ROOT / "scripts/research_followup.py",
             ROOT / "scripts/research_ablation.py", ROOT / "scripts/research_r4.py"]
    paths.extend(ROOT / "src/alpha_connectome" / name for name in (
        "research_neural.py", "research_ridge.py", "research_lgb.py", "research_mlp.py",
        "research_gru.py", "research_tcn.py", "research_ssm.py", "research_attention.py",
        "research_groups.py", "research_kernel.py", "research_reservoir.py", "research_kalman.py",
        "research_regimes.py", "research_meta.py", "research_targets.py", "research_memory.py",
        "research_mingru.py", "research_structured_ssm.py", "research_encoder_gru.py",
        "research_mlp_x1.py", "research_lgb_x0.py", "native_gru.cpp",
    ))
    artifacts = []
    for stage in ("P1", "P1_extensions", "P2", "P3", "P4", "R4"):
        artifacts.append(EVIDENCE / f"{stage}/protocol.json")
    for root in ("P1", "P2", "P3"):
        artifacts.extend(EVIDENCE / root / f"scaler_{representation}.npz" for representation in ("X0", "X1"))
    artifacts.extend(EVIDENCE / f"P1/selections/{name}.json" for name in P1_BASE)
    artifacts.extend(EVIDENCE / f"P1_extensions/selections/{name}.json" for name in P1_EXT)
    artifacts.extend(EVIDENCE / f"P2/selections/{name}.json" for name in P2_BASE)
    artifacts.extend(EVIDENCE / f"P3/selections/{name}.json" for name in P3_BASE)
    artifacts.extend(EVIDENCE / f"P4/selections/{name}.json" for name in P4_BASE)
    artifacts.extend(EVIDENCE / f"R4/selections/{name}.json" for name in R4_BASE)
    artifacts.extend(EVIDENCE / f"blends/selections/{name}.json" for name in ("C0", "C1"))
    artifacts.extend(EVIDENCE / f"P2/compositions/blends/selections/{name}.json"
                     for name in ("C0-R1", "C1-R1", "C0-LGB", "C1-LGB"))
    artifacts.extend(EVIDENCE / f"P2/compositions/meta/{name}/fit/selection.json"
                     for name in ("C2-STACK", "C3-RESIDUAL"))
    artifacts.append(EVIDENCE / "P2/regimes/Q-PREFIX4/fit/manifest.json")
    return {"schema": "universal_comparison_u512_history_inventory_v1", "membership_sha256": config["membership_sha256"],
            "stages": list(STAGES), "training_overlap": overlaps,
            "code_sha256": {path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths},
            "artifact_sha256": {path.relative_to(ROOT).as_posix(): file_hash(path) for path in artifacts}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "run"))
    parser.add_argument("--stage", choices=STAGES)
    args = parser.parse_args()
    if args.action == "inventory":
        result = inventory()
    else:
        if args.stage is None:
            parser.error("run requires --stage")
        result = run(args.stage)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
