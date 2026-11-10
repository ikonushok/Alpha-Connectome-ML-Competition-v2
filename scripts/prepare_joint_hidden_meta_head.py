"""Freeze the no-run Meta2048 recipe for the joint E10 hidden-state ridge head."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
from datetime import datetime, timezone

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "configs/experiment_joint_hidden_meta_head_v1.r4.freeze.json"
SUPERSEDED = ROOT / "configs/experiment_joint_hidden_meta_head_v1.r3.freeze.json"
META_SHA = "8b4f8818071aa6a851006c18df3f8a5a4f4dbec5ec307a3b5686c978ffed1fee"
FOLDS_SHA = "30def6815be923654a24c4ce70a13eec61a8c68c29e7b39f31ba93793aaff82c"
U512_SHA = "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"


def canonical_hash(value) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def local(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def bind(paths: list[Path]) -> dict[str, dict[str, int | str]]:
    result = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        result[local(path)] = {"sha256": file_hash(path), "bytes": path.stat().st_size}
    return result


def oof_sources() -> list[Path]:
    paths: list[Path] = []
    a10 = ROOT / "artifacts/runs/residual_lgb_a10l_20261102_r2/oof"
    specialists = ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103"
    for fold in range(4):
        paths.append(ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta/oof"
                     / f"fold{fold}/LIN.npz")
        a10c_marker = (ROOT / "artifacts/runs/residual_catboost_a10c_20261102/oof"
                       / f"fold{fold}/A10C/complete.json")
        a10c = read(a10c_marker)
        if a10c.get("status") != "complete":
            raise ValueError(f"incomplete A10C OOF fold: {fold}")
        a10c_attempt = a10c_marker.parent / a10c["attempt"]
        a10c_fit = a10c_attempt / "fit.json"
        if file_hash(a10c_fit) != a10c["fit_sha256"]:
            raise ValueError(f"A10C OOF fit hash mismatch: {a10c_fit}")
        paths.extend([a10c_marker, a10c_fit])
        for target, expected in enumerate(a10c["models_sha256"]):
            model = a10c_attempt / f"t{target}.cbm"
            if file_hash(model) != expected:
                raise ValueError(f"A10C OOF model hash mismatch: {model}")
            paths.extend([model, a10c_attempt / f"t{target}.json"])
        a10_dir = a10 / f"fold{fold}/A10L/attempt_001"
        paths.extend([a10_dir / "fit.json", a10_dir / "t0.txt", a10_dir / "t1.txt"])
        for recipe in ("A11L", "A12L"):
            pair = specialists / f"{recipe}/oof/full/fold{fold}/models/pair_complete.json"
            paths.append(pair)
            marker = read(pair)
            if marker.get("status") != "complete":
                raise ValueError(f"incomplete OOF pair: {pair}")
            for name, expected in marker["files_sha256"].items():
                child = pair.parent / name
                if file_hash(child) != expected:
                    raise ValueError(f"OOF pair hash mismatch: {child}")
                paths.append(child)
    return paths


def validate_oof_memberships(meta: list[int], fold_index: list[int]) -> dict:
    checks = []
    for fold in range(4):
        expected = [seq_ix for seq_ix, owner in zip(meta, fold_index, strict=True) if owner != fold]
        held = {seq_ix for seq_ix, owner in zip(meta, fold_index, strict=True) if owner == fold}
        records: list[tuple[str, list[int]]] = []
        a10c_marker = (ROOT / "artifacts/runs/residual_catboost_a10c_20261102/oof"
                       / f"fold{fold}/A10C/complete.json")
        a10c_fit = read(a10c_marker.parent / read(a10c_marker)["attempt"] / "fit.json")
        records.append(("A10C", a10c_fit["training_sequences"]))
        a10l_fit = read(ROOT / "artifacts/runs/residual_lgb_a10l_20261102_r2/oof"
                        / f"fold{fold}/A10L/attempt_001/fit.json")
        records.append(("A10L", a10l_fit["training_sequences"]))
        for recipe in ("A11L", "A12L"):
            directory = (ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103"
                         / f"{recipe}/oof/full/fold{fold}/models")
            records.extend((f"{recipe}-R{head}", read(directory / f"R{head}.json")["train_ids"])
                           for head in (0, 1))
        for name, ids in records:
            ids = [int(value) for value in ids]
            if ids != expected or len(ids) != 1536 or len(set(ids)) != 1536 or set(ids) & held:
                raise ValueError(f"{name} fold{fold} training membership changed")
            checks.append({"component": name, "held_fold": fold, "training_count": len(ids),
                           "training_membership_sha256": canonical_hash(ids), "held_overlap": 0})
    return {"status": "PASS", "checks": checks}


def memory_snapshot() -> dict[str, int | bool]:
    buffer = ctypes.create_string_buffer(64)
    struct.pack_into("I", buffer, 0, 64)
    ok = bool(ctypes.windll.kernel32.GlobalMemoryStatusEx(buffer))
    values = struct.unpack("II7Q", buffer.raw)
    disk = shutil.disk_usage(ROOT)
    return {
        "global_memory_status_ok": ok,
        "ram_total_bytes": int(values[2]),
        "ram_available_bytes": int(values[3]),
        "workspace_disk_total_bytes": int(disk.total),
        "workspace_disk_free_bytes": int(disk.free),
    }


def nvidia_csv(query: str) -> list[str]:
    command = ["nvidia-smi", f"--query-{query.split(':', 1)[0]}={query.split(':', 1)[1]}",
               "--format=csv,noheader,nounits"]
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def preflight() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the frozen recipe")
    free, total = torch.cuda.mem_get_info(0)
    return {
        "observed_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": {
            "device": "cuda:0",
            "name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "free_bytes_torch": int(free),
            "total_bytes_torch": int(total),
            "inventory": nvidia_csv("gpu:index,name,uuid,driver_version,memory.total,memory.free,compute_cap"),
            "compute_processes": nvidia_csv("compute-apps:pid,process_name,used_gpu_memory"),
            "foreign_processes_are_telemetry_only": True,
        },
        "host": memory_snapshot(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "platform": platform.platform(),
        },
        "numerical_resource_limits": None,
        "interpretation": "Telemetry captured; no training or data access was performed.",
    }


def build() -> dict:
    split_path = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/split.json"
    folds_path = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/folds.json"
    u512_path = ROOT / "configs/universal_compare_u512.json"
    split, folds_doc, u512 = read(split_path), read(folds_path), read(u512_path)
    meta = [int(value) for value in split["memberships"]["meta"]]
    fold_sets = [[int(value) for value in folds_doc["folds"][str(index)]] for index in range(4)]
    if len(meta) != 2048 or len(set(meta)) != 2048:
        raise ValueError("Meta2048 identity changed")
    if folds_doc["folds_sha256"] != FOLDS_SHA or [len(values) for values in fold_sets] != [512] * 4:
        raise ValueError("four fixed Meta folds changed")
    owner = {seq_ix: fold for fold, values in enumerate(fold_sets) for seq_ix in values}
    if set(owner) != set(meta):
        raise ValueError("folds are not an exact Meta2048 partition")
    fold_index = [owner[seq_ix] for seq_ix in meta]
    if canonical_hash(meta) != META_SHA or canonical_hash(fold_sets) != FOLDS_SHA:
        raise ValueError("ordered Meta membership/fold vector changed")
    u512_ids = [int(value) for value in u512["ordered_seq_ix"]]
    if canonical_hash(u512_ids) != U512_SHA or len(u512_ids) != 512:
        raise ValueError("U512 binding changed")
    if set(meta) & set(u512_ids) or set(split["memberships"]["base"]) & set(u512_ids):
        raise ValueError("Meta/Base overlap with U512")
    oof_membership_validation = validate_oof_memberships(meta, fold_index)

    static = [
        ROOT / "docs/data_contract.md",
        ROOT / "docs/model_results.md",
        ROOT / "src/alpha_connectome/features.py",
        split_path,
        folds_path,
        u512_path,
        ROOT / "artifacts/runs/research_v2/joint_lower_square_e10_fast_20261109/protocol.r2.freeze.json",
        ROOT / "artifacts/runs/research_v2/joint_lower_square_e10_fast_20261109/result.json",
        ROOT / "artifacts/runs/research_v2/a18_e10_50_50_20261109/fast_160_80_112/protocol.freeze.json",
        ROOT / "artifacts/runs/research_v2/a18_e10_50_50_20261109/fast_160_80_112/result.json",
        ROOT / "artifacts/runs/research_v2/a18_e10_50_50_20261109/fast_160_80_112/fast_release.py",
        ROOT / "configs/experiment_a14_scale_blend_v1.r8.u512.freeze.json",
        ROOT / "artifacts/runs/post_a16_joint_20261106/meta/leader_freeze.json",
        ROOT / "artifacts/runs/research_v2/a18_e10_50_50_20261109/submission_r5/package/BUILD.json",
        ROOT / "artifacts/runs/research_v2/a18_e10_50_50_20261109/submission_r5/package/native_runtime.json",
        ROOT / "artifacts/runs/research_v2/T01/e10_s17_base6144/epoch-010.pt",
        ROOT / "artifacts/runs/research_v2/T01/e10_s17_base6144/scaler.npz",
        ROOT / "artifacts/runs/research_v2/T01/e10_s17_base6144/fit.membership.json",
        ROOT / "artifacts/runs/research_v2/freshness_regimes_20261109/trained_d01_lin_v1/protocol.freeze.json",
        ROOT / "artifacts/runs/research_v2/freshness_regimes_20261109/trained_d01_lin_v1/run.py",
        ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/u512/metrics.json",
        SUPERSEDED,
    ]
    source_bindings = bind(static + oof_sources())
    fast_result = read(ROOT / "artifacts/runs/research_v2/a18_e10_50_50_20261109/fast_160_80_112/result.json")
    current_control = read(ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/u512/metrics.json")
    k1 = read(ROOT / "configs/experiment_a14_scale_blend_v1.r8.u512.freeze.json")
    k3 = read(ROOT / "artifacts/runs/post_a16_joint_20261106/meta/leader_freeze.json")
    k1_fold_weights = []
    for head in range(2):
        formula = k1["formula"][head]
        selected, = [candidate for candidate in formula["rho_candidates"]
                     if candidate["rho"] == formula["rho"]]
        weights = [entry["weights"] for entry in selected["inner"]]
        if len(weights) != 4 or any(len(route_weights) != 4 for route_weights in weights):
            raise ValueError("K1 fold/route weights changed")
        k1_fold_weights.append(weights)
    k3_fold_weights = k3["K3"]["fold_weights"]
    if len(k3_fold_weights) != 2 or any(len(values) != 4 for values in k3_fold_weights):
        raise ValueError("K3 fold weights changed")
    protocol = {
        "schema": "joint_hidden_meta_head_recipe_v1",
        "status": "recipe_r4_frozen_run_closed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "task_spec": {
            "goal": "Test whether one fixed affine GPU ridge head over FAST, E10 and all E10 layer-state blocks reaches mean Global WP 0.45.",
            "non_goals": "No new upstream model, seed, fold, feature selection, lambda grid, nonlinear head, Screen/Confirm, U512 scoring, submission, docs publication or Git publication.",
            "source_of_truth": "docs/data_contract.md; exact ordered Meta2048/folds; exact U512 binding; sealed joint diagnostic.",
            "reuse": "Reuse exact folds, scorer, E10 checkpoint/scaler, FAST formula/caps and saved upstream OOF checkpoints. Existing research_meta.py is CPU-only and D01 is tied to another feature/membership contract, so neither is an admissible runner unchanged.",
            "deliverables": "This file freezes the scientific recipe and preflight only. Execution implementation, tests, reviews and authorization remain required.",
            "primary_role": "agents/experiment_manager.md",
            "review_order": ["agents/leakage_reproducibility_reviewer.md", "agents/validation_reviewer.md"],
        },
        "split": {
            "name": "exact ordered Meta2048",
            "ordered_seq_ix": meta,
            "membership_sha256": META_SHA,
            "fold_index": fold_index,
            "fold_index_sha256": canonical_hash(fold_index),
            "folds_sha256": FOLDS_SHA,
            "seed": 17,
            "fold_counts": [fold_index.count(index) for index in range(4)],
            "whole_sequences_only": True,
            "u512_overlap": 0,
            "base_u512_overlap": 0,
        },
        "feature_contract": {
            "predictors_per_target": 195,
            "ordered_blocks": ["FAST_target:1", "E10_t0_t1:2", "upper64", "lower64", "upper64_squared_float32"],
            "formula": "x_h(t)=[FAST_h(t),E10_0(t),E10_1(t),upper_0:64(t),lower_0:64(t),float32(upper_0:64(t)^2)]",
            "target_specific_difference": "Only FAST_h differs between target heads; both heads see both frozen E10 outputs and the same 192 state features.",
            "warmup": "All upstream states process rows 0..98; exposed state blocks are zeroed after inference on rows 0..98; those rows are not scored or fitted.",
            "causality": "Current-row frozen causal states/predictions only; seq_ix is a key; no true/predicted scale, target, mask or future-row feature.",
            "dtype": "upstream and constructed predictors float32; upper squares computed in float32; sufficient moments and solve float64.",
        },
        "upstream_oof_contract": {
            "FAST": "For held fold k, rebuild FAST 160/80/112 with A10C/A10L and A11L/A12L residual checkpoints trained on the other three Meta folds, K1 route weights selected without fold k, and K3 weights selected without fold k. Reuse Base-only models, gate, scalers and the fixed 50/50 E10 blend. GPU inference only.",
            "fold_blend_weights": {"K1_target_fold_route_source": k1_fold_weights,
                                     "K3_target_fold_source": k3_fold_weights,
                                     "A18_E10": [0.5, 0.5]},
            "forbidden_shortcut": "Final all-Meta upstream checkpoints, final K1/K3 weights and saved full-300 OOF arrays are forbidden for OOF head fitting/scoring; they leak or change the frozen control.",
            "E10": "One immutable Base6144 epoch-010 model/scaler for every fold; eval/inference_mode; explicit zero initial state per sequence; GPU only.",
            "final_stack_fit": "After OOF gate, train the single final head on all Meta2048 using upstream OOF features, then apply it with the final all-Meta FAST runtime outside Meta.",
            "membership_validation": oof_membership_validation,
        },
        "model": {
            "family": "two independent target-wise affine ridge heads",
            "equation": "yhat_h=clip(b_h+x_h beta_h,-2,2)",
            "loss": "sum_i w_i*(clip(y_i,-2,2)-b-x_i beta)^2/sum_i w_i + 0.001*||beta_standardized||_2^2",
            "weights": "w_i=abs(clip(y_i,-2,2)); need_prediction rows only",
            "scaler": "Per head and outer fold, weighted mean/std from that fold's three training folds only. Final scaler uses all Meta OOF rows. Variance <=1e-24 is inactive with coefficient zero.",
            "ridge_lambda": 0.001,
            "lambda_selection": "Fixed from the repository's canonical research_meta ridge contract; no search.",
            "solver": "torch CUDA float64 centered normal equations; unpenalized intercept; Cholesky with finite/residual checks; any failure stops, with no CPU or pseudoinverse fallback.",
            "initialization": "not applicable: deterministic closed-form solve",
            "optimizer_scheduler_epochs": "not applicable",
            "checkpoint_policy": "Exactly four fold coefficient artifacts plus one final artifact after gate; no best-checkpoint selection.",
            "determinism": "torch deterministic algorithms; TF32 off; cudnn benchmark off; fixed fold order.",
        },
        "oof_evaluation": {
            "metric": "canonical pooled Global WP per t0/t1 then arithmetic mean; need_prediction; float32 clip[-2,2]; abs(clipped target); sequence-WP is never averaged",
            "control": "Fold-matched FAST 160/80/112 OOF prediction generated from the same upstream fold artifacts.",
            "bootstrap": "2000 paired whole-sequence resamples, seed 20261109, candidate minus FAST.",
            "gate": {
                "candidate_mean_strictly_above_control": True,
                "both_target_deltas_strictly_above_zero": True,
                "paired95_mean_delta_lower_strictly_above_zero": True,
            },
            "gate_failure": "Stop. Do not final-fit or open U512.",
        },
        "comparison_binding": {
            "membership": "exact ordered U512",
            "membership_sha256": U512_SHA,
            "sequence_count": 512,
            "processed_rows": 10_240_000,
            "scored_rows": 10_189_312,
            "canonical_table_control": {"name": "A16-ENS: A14 + A11L-LIN", **current_control},
            "parent_FAST": {"name": "A18-E10-FAST 160/80/112", **fast_result["metrics"]["fast"]},
            "future_gate": "After a separate authorization: candidate mean WP >=0.45, candidate mean > FAST, both target deltas vs FAST >0, and paired95 mean delta lower >0.",
            "development_reused": True,
            "independent_holdout_claim": False,
        },
        "artifact_policy": {
            "streaming": "Store packed upper-triangular per-sequence float64 sufficient moments and hashes; do not cache raw hidden states or duplicate full predictions.",
            "estimated_packed_moments_bytes": 2 * 2048 * (196 * 197 // 2) * 8,
            "evidence_set": "One future run directory containing protocol, source manifest, ledger, moments, fold/final coefficients, parity, metrics and reviews.",
        },
        "stage_order": [
            "implement and synthetic-test exact OOF FAST/E10 feature replay plus GPU ridge",
            "refresh resource telemetry; leakage and validation reviews",
            "obtain separate run authorization",
            "generate Meta OOF sufficient moments",
            "fit and score four fold heads",
            "apply frozen OOF gate",
            "if pass, final fit and coefficient/parity freeze",
            "obtain separate exact-U512 authorization",
            "score once on exact U512 and apply future gate",
        ],
        "permissions": {
            "preparation_and_preflight": True,
            "external_train_data_read": False,
            "meta_feature_generation": False,
            "model_fit": False,
            "final_fit": False,
            "u512_read_or_score": False,
            "screen_confirm_submission": False,
            "docs_or_git_publication": False,
        },
        "preflight": preflight(),
        "source_bindings": source_bindings,
        "reviews": {
            "leakage": {"verdict": "PASS_WITH_RISKS_FOR_RECIPE_ONLY", "risk": "Stacking is valid only with fold-matched A10C/A10L/A11L/A12L checkpoints and fold-matched K1/K3 weights; every final all-Meta component is prohibited on held Meta folds."},
            "validation": {"verdict": "STATIC_PROTOCOL_ONLY", "evidence_level": "L0", "unverified": "No runner, synthetic test, Meta rows, fit, OOF score or U512 score was executed."},
        },
        "limitations": [
            "The 0.451607 diagnostic is an adaptive in-sample oracle span on reused U512, not an expected trained score.",
            "The head has 195 predictors per target and may regress strongly from the oracle ceiling despite ridge and 2048 sequence groups.",
            "OOF/full upstream distribution shift remains: final FAST is fitted on all Meta while the head is trained from fold-matched FAST OOF features.",
            "U512 is reused development evidence and cannot restore independent holdout status.",
        ],
        "supersedes": {"path": local(SUPERSEDED), "sha256": file_hash(SUPERSEDED),
                       "reason": "r3 proved upstream memberships; r4 also binds the four fold-specific A14 LIN artifacts required to reconstruct K1 without loading the final all-Meta linear model."},
    }
    protocol["payload_sha256"] = canonical_hash(protocol)
    return protocol


def verify(protocol: dict) -> None:
    payload = dict(protocol)
    expected = payload.pop("payload_sha256")
    if canonical_hash(payload) != expected:
        raise ValueError("protocol payload hash mismatch")
    if canonical_hash(protocol["split"]["ordered_seq_ix"]) != META_SHA:
        raise ValueError("Meta membership hash mismatch")
    if canonical_hash(protocol["split"]["fold_index"]) != protocol["split"]["fold_index_sha256"]:
        raise ValueError("fold vector hash mismatch")
    for name, binding in protocol["source_bindings"].items():
        path = ROOT / name
        if path.stat().st_size != binding["bytes"] or file_hash(path) != binding["sha256"]:
            raise ValueError(f"source binding changed: {name}")
    if any(value for key, value in protocol["permissions"].items() if key != "preparation_and_preflight"):
        raise ValueError("execution permission accidentally opened")


def main() -> None:
    if "--verify" in os.sys.argv:
        protocol = read(OUTPUT)
        verify(protocol)
        print(f"PASS {OUTPUT.relative_to(ROOT)} {file_hash(OUTPUT)}")
        return
    protocol = build()
    verify(protocol)
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite frozen recipe: {OUTPUT}")
    OUTPUT.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"FROZEN_NO_RUN {OUTPUT.relative_to(ROOT)} {file_hash(OUTPUT)}")


if __name__ == "__main__":
    main()
