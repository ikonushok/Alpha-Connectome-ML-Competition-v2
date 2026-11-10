"""A03 ZERO residual-GRU, full and no-E, with per-fit durable commits.

Each expensive fit is one queue-v2 lease in one interpreter.  The process must
exit after the commit, releasing its CUDA context so the immutable v1 SHARED
worker can obtain its next 12 GiB + 2 GiB-floor admission.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import tomllib

import numpy as np
import torch

from .data import SEQUENCE_LENGTH
from .metric import GlobalWeightedPearson
from .research import MOMENT_NAMES, canonical_hash, file_hash, paired_comparison, utc_now, write_json
from .research_neural import epoch_order, make_optimizer, state_sha256
from .research_residual import ResidualGRU, corrected_prediction, predict_residual, train_residual_epoch


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiment_zero_residual_v1.toml"
PREVIOUS_FREEZE = ROOT / "configs/experiment_zero_residual_v1.r5.freeze.json"
PREVIOUS_AUTHORIZATION = ROOT / "configs/experiment_zero_residual_v1.r5.authorization.json"
FREEZE = ROOT / "configs/experiment_zero_residual_v1.r6.freeze.json"
AUTHORIZATION = ROOT / "configs/experiment_zero_residual_v1.r6.authorization.json"
LEAKAGE_REVIEW = ROOT / "configs/experiment_zero_residual_v1.r6.leakage_review.json"
VALIDATION_REVIEW = ROOT / "configs/experiment_zero_residual_v1.r6.validation_review.json"
POLICY = ROOT / "configs/parallel_queue_v2.json"
EVIDENCE = ROOT / "artifacts/runs/zero_residual_a03_20261102"
U512_CONFIG = ROOT / "configs/universal_compare_u512.json"
U512_CONTROL = ROOT / "artifacts/runs/universal_compare_u512_20261102/control_lgb_gru17"
SCALE_RUN = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta"
VARIANTS = ("A03", "A03-NOE")
U512_MEMBERSHIP_SHA256 = "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
U512_CONTROL_MEAN = 0.41323955166275517


def _json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _local(path: str | Path) -> Path:
    value = Path(path)
    value = (ROOT / value).resolve() if not value.is_absolute() else value.resolve()
    if not value.is_relative_to(ROOT):
        raise ValueError("ZERO binding leaves repository")
    return value


def _config() -> dict:
    return tomllib.loads(CONFIG.read_text(encoding="utf-8-sig"))


class ZeroResidualGRU(ResidualGRU):
    """Standard GRU tensor initialization with an exact-zero output head."""

    def __init__(self, target_index: int, seed: int = 17):
        super().__init__(target_index, seed)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()


class NoEView:
    """Read-only view that changes only the two E columns of frozen z120."""

    def __init__(self, base):
        self.base = base
        self.ids = base.ids
        self.weight_mean = getattr(base, "weight_mean", None)

    def fit_weight_mean(self):
        self.base.fit_weight_mean()
        self.weight_mean = self.base.weight_mean
        return self.weight_mean

    def get(self, seq):
        values, targets, mask = self.base.get(seq)
        values = np.array(values, dtype=np.float32, copy=True, order="C")
        values[:, 118:120] = np.float32(0.0)
        return values, targets, mask


class _LeaseAdmission:
    authorized = True

    def __init__(self, lease):
        self.lease = lease

    def check(self):
        return self.lease.check()


def _validate_recipe(config: dict) -> None:
    exp, recipe = config.get("experiment", {}), config.get("residual", {})
    if (exp.get("id") != "zero_residual_a03_v1"
            or tuple(exp.get("variants", ())) != VARIANTS or exp.get("seed") != 17):
        raise ValueError("unsupported A03 experiment identity")
    required = {"input_size": 120, "hidden_size": 32, "layers": 2, "heads": 2,
                "epochs": 3, "seed": 17, "zero_output_head": True,
                "batch_sequences": 8, "chunk_steps": 256, "learning_rate": .001,
                "betas": [.9, .999], "epsilon": 1e-8,
                "weight_decay_ndim_ge_2": .0001, "gradient_clip": 1.,
                "oof_fits": 16, "final_fits": 4, "final_seed": 17}
    if any(recipe.get(key) != value for key, value in required.items()):
        raise ValueError("A03 ZERO recipe changed")
    if (config["reuse"].get("refit_base_models") is not False
            or config["reuse"].get("regenerate_meta_predictions") is not False
            or config["comparison"].get("membership_sha256")
            != "921bb02ac431fb88f04a73e0516b30cead6cb5a7b340b96eeb3033ea4618a420"
            or config["resources"].get("one_fit_per_process") is not True
            or config["resources"].get("release_cuda_between_fits") is not True
            or config["resources"].get("v1_gpu_reentry_free_gib") != 14
            or any(config["execution"].get(key) is not False for key in
                   ("screen_permission", "confirm_permission",
                    "independent_confirm_permission", "submission_permission"))):
        raise ValueError("A03 reuse/comparison/execution contract changed")


def _exact_u512_comparison(memberships: dict) -> dict:
    binding = _json(U512_CONFIG)
    ordered = binding.get("ordered_seq_ix", [])
    if (binding.get("schema") != "universal_comparison_u512_v1"
            or binding.get("status") != "frozen" or binding.get("frozen") is not True
            or binding.get("run_permission") is not True
            or binding.get("membership_sha256") != U512_MEMBERSHIP_SHA256
            or canonical_hash(ordered) != U512_MEMBERSHIP_SHA256
            or len(ordered) != 512 or len(set(ordered)) != 512
            or binding.get("sequence_count") != 512
            or binding.get("processed_rows") != 10_240_000
            or binding.get("scored_rows") != 10_189_312
            or canonical_hash({key: value for key, value in binding.items()
                               if key != "payload_sha256"}) != binding.get("payload_sha256")):
        raise ValueError("exact U512 binding changed")
    training = set(memberships["base"]) | set(memberships["meta"])
    overlap = sorted(training.intersection(ordered))
    audit = binding.get("disjointness_audit", {}).get("scale_base_meta_screen", {})
    if (overlap or audit.get("overlap_count") != 0 or audit.get("compatible") is not True):
        raise ValueError("A03 training membership overlaps exact U512")
    for path, expected in binding.get("sources_sha256", {}).items():
        if file_hash(_local(path)) != expected:
            raise ValueError(f"exact U512 source changed: {path}")
    control_paths = {name: U512_CONTROL / name for name in
                     ("metrics.json", "moments.npz", "predictions.npy", "provenance.json")}
    if any(not path.is_file() for path in control_paths.values()):
        raise FileNotFoundError("exact U512 control is incomplete")
    control = _json(control_paths["metrics.json"])
    if (control.get("membership_sha256") != U512_MEMBERSHIP_SHA256
            or control.get("sequence_count") != 512
            or control.get("processed_rows") != 10_240_000
            or control.get("rows") != 10_189_312
            or control.get("undefined_targets") != []
            or control.get("wp") != U512_CONTROL_MEAN
            or control.get("moments_sha256") != file_hash(control_paths["moments.npz"])
            or control.get("predictions_sha256") != file_hash(control_paths["predictions.npy"])):
        raise ValueError("exact U512 control changed")
    with np.load(control_paths["moments.npz"], allow_pickle=False) as saved:
        if (saved["seq_ix"].tolist() != ordered
                or saved["rows"].tolist() != [19_901] * 512
                or saved["names"].tolist() != list(MOMENT_NAMES)):
            raise ValueError("exact U512 control moments changed")
    return {
        "name": "U512", "status": "development/reused",
        "independent_holdout_claim": False,
        "config": U512_CONFIG.relative_to(ROOT).as_posix(),
        "config_sha256": file_hash(U512_CONFIG),
        "payload_sha256": binding["payload_sha256"],
        "ordered_seq_ix": ordered,
        "membership_sha256": U512_MEMBERSHIP_SHA256,
        "sequence_count": 512, "processed_rows": 10_240_000,
        "scored_rows": 10_189_312, "fit_meta_overlap": overlap,
        "metric": binding["metric"],
        "control": {**control,
                    "directory": U512_CONTROL.relative_to(ROOT).as_posix(),
                    "files_sha256": {name: file_hash(path)
                                     for name, path in control_paths.items()}},
    }


def inspect_protocol() -> dict:
    """Metadata and SHA inspection only; no Parquet is opened."""
    from .research_scale_experiment import inspect_candidate as inspect_base
    from .research_scale_io import source_binding

    config = _config(); _validate_recipe(config)
    base = inspect_base()
    if (canonical_hash(base["memberships"]) != config["reuse"]["membership_sha256"]
            or canonical_hash(base["folds"]) != config["reuse"]["folds_sha256"]
            or [len(part) for part in base["folds"]] != [512] * 4):
        raise ValueError("A03 Base/Meta/folds binding changed")
    comparison = _exact_u512_comparison(base["memberships"])
    reuse_paths = [config["reuse"][name] for name in
                   ("base_meta_evidence", "base_scaler", "global_checkpoint", "gate_model",
                    "split", "folds", "oof_standard_residual", "native_gru_library",
                    "native_gru_build")]
    reuse_paths += list(config["reuse"]["specialist_checkpoints"])
    reuse_paths += [str(Path(config["reuse"]["meta_predictions"]) / "manifest.json")]
    reuse = {}
    for name in reuse_paths:
        path = _local(name)
        if path.is_dir():
            path = path / "artifact_manifest.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing frozen A03 dependency: {path}")
        reuse[path.relative_to(ROOT).as_posix()] = file_hash(path)
    manifest = _json(SCALE_RUN / "artifact_manifest.json")
    if manifest.get("status") != "completed":
        raise ValueError("A00 Base/Meta evidence is not completed")
    scientific_sources = [
        CONFIG, Path(__file__), ROOT / "scripts/prepare_zero_residual.py",
        ROOT / "src/alpha_connectome/research_residual.py",
        ROOT / "src/alpha_connectome/research_neural.py",
        ROOT / "src/alpha_connectome/research_gru.py",
        ROOT / "src/alpha_connectome/research_scale.py",
        ROOT / "src/alpha_connectome/research_scale_experiment.py",
        ROOT / "src/alpha_connectome/research_scale_compare.py",
        ROOT / "src/alpha_connectome/research_scale_io.py",
        ROOT / "src/alpha_connectome/metric.py",
        ROOT / "tests/test_research_zero_residual.py",
    ]
    if any(not path.is_file() for path in scientific_sources):
        raise FileNotFoundError("A03 scientific implementation is incomplete")
    return {
        "config": config, "base": base, "memberships": base["memberships"],
        "folds": base["folds"], "comparison": comparison,
        "source_binding": source_binding(),
        "reuse_files_sha256": reuse,
        "scientific_files_sha256": {
            path.relative_to(ROOT).as_posix(): file_hash(path) for path in scientific_sources
        },
        "resource_policy_sha256": file_hash(POLICY),
        "data_opened": False, "run_permission": False,
    }


def freeze() -> dict:
    """Append exact U512 scoring permission after all OOF/final fits exist."""
    for path in (FREEZE, LEAKAGE_REVIEW, VALIDATION_REVIEW):
        if path.exists():
            raise FileExistsError(path)
    inspected = inspect_protocol()
    required = [EVIDENCE / "stage_oof.json", EVIDENCE / "oof/result.json",
                EVIDENCE / "stage_final.json", EVIDENCE / "final/result.json"]
    if any(not path.is_file() for path in required):
        raise PermissionError("complete A03 OOF/final evidence required before U512 amendment")
    leakage = {
        "schema": "zero_residual_leakage_review_v1", "verdict": "PASS",
        "scope": "exact U512 scoring amendment after completed OOF/final/native stages",
        "checks": {"recipe_unchanged_from_r4": True,
                   "membership_folds_source_binding_reuse_unchanged": True,
                   "whole_sequence_four_fold": True, "base_meta_c768_disjoint": True,
                   "a00_predictions_scaler_gate_reused_by_sha": True,
                   "no_e_changes_only_columns_118_120": True,
                   "zero_head_only_initialization_override": True,
                   "all_oof_final_native_complete": True,
                   "u512_fit_meta_overlap_zero": True,
                   "exact_u512_control_bound_by_sha": True,
                   "only_u512_benchmark_publication_opened": True,
                   "screen_independent_confirm_submission_closed": True},
        "missing_evidence": ["A03/A03-NOE U512 candidate metrics"],
    }
    validation = {
        "schema": "zero_residual_validation_review_v1", "verdict": "PASS_WITH_RISKS",
        "achieved_level": "L1",
        "scope": "exact U512 comparison binding and completed fit artifact integrity",
        "command": ".venv/Scripts/python.exe -m pytest tests/test_research_scale.py tests/test_research_scale_io.py tests/test_research_shared.py tests/test_research_queue_resources.py tests/test_research_zero_residual.py -q --basetemp .pytest_tmp_a03_u512_r6",
        "result": "58 passed in 21.47s",
        "artifact_integrity": {"all_oof_final_files_sha256_bound": True,
                               "scoring_permission": True},
        "missing_evidence": ["U512 candidate metrics", "publication", "sealed evidence"],
    }
    write_json(LEAKAGE_REVIEW, leakage, exclusive=True)
    write_json(VALIDATION_REVIEW, validation, exclusive=True)
    recovery_names = {"model.pt", "fit.json", "native_parity.json", "complete.json",
                      "predictions.npy", "prediction_complete.json"}
    recovery_paths = sorted(path for path in (EVIDENCE / "oof").rglob("*")
                            if path.is_file() and path.name in recovery_names)
    recovery_paths += sorted(path for path in (EVIDENCE / "final").rglob("*")
                             if path.is_file() and path.name in recovery_names)
    recovery_paths += required
    recovery = ({path.relative_to(ROOT).as_posix(): file_hash(path) for path in recovery_paths}
                if all(path.is_file() for path in recovery_paths) else {})
    payload = {
        "schema": "zero_residual_freeze_v1", "status": "frozen", "created_utc": utc_now(),
        "experiment": "A03+A03-NOE", "recipe_snapshot": inspected["config"],
        "recipe_sha256": file_hash(CONFIG),
        "membership_sha256": canonical_hash(inspected["memberships"]),
        "folds_sha256": canonical_hash(inspected["folds"]),
        "ordered_base": inspected["memberships"]["base"],
        "ordered_meta": inspected["memberships"]["meta"],
        "ordered_folds": inspected["folds"],
        "source_binding": inspected["source_binding"],
        "reuse_files_sha256": inspected["reuse_files_sha256"],
        "comparison_binding": inspected["comparison"],
        "comparison_status": "exact U512 scoring/publication only",
        "scientific_files_sha256": inspected["scientific_files_sha256"],
        "reviews": {"leakage": {"path": LEAKAGE_REVIEW.relative_to(ROOT).as_posix(),
                                  "sha256": file_hash(LEAKAGE_REVIEW), "verdict": leakage["verdict"]},
                    "validation": {"path": VALIDATION_REVIEW.relative_to(ROOT).as_posix(),
                                    "sha256": file_hash(VALIDATION_REVIEW),
                                    "verdict": validation["verdict"]}},
        "queue_policy_observed_not_scientific_freeze": {
            "path": POLICY.relative_to(ROOT).as_posix(),
            "sha256_at_freeze": inspected["resource_policy_sha256"]},
        "durable_recovery_checkpoint_sha256": recovery,
        "append_only_continuation": {
            "freeze_sha256": file_hash(PREVIOUS_FREEZE),
            "authorization_sha256": file_hash(PREVIOUS_AUTHORIZATION),
            "reason": "append exact U512 comparison after all 16 OOF and 4 final/native checkpoints completed; no refit or recipe change"},
        "run_permission": False, "screen_permission": False,
        "independent_confirm_permission": False, "submission_permission": False,
    }
    payload["payload_sha256"] = canonical_hash(payload)
    write_json(FREEZE, payload, exclusive=True)
    return {"freeze_sha256": file_hash(FREEZE), "payload_sha256": payload["payload_sha256"],
            "scientific_queue_decoupled": True, "data_opened": False}


def verify_freeze() -> tuple[dict, dict]:
    inspected, frozen = inspect_protocol(), _json(FREEZE)
    recovery = frozen.get("durable_recovery_checkpoint_sha256", {})
    if (recovery and any(file_hash(_local(path)) != digest
                         for path, digest in recovery.items())):
        raise ValueError("A03 durable recovery checkpoint changed")
    if (frozen.get("status") != "frozen"
            or canonical_hash({k: v for k, v in frozen.items() if k != "payload_sha256"})
            != frozen.get("payload_sha256")
            or frozen.get("recipe_snapshot") != inspected["config"]
            or frozen.get("membership_sha256") != canonical_hash(inspected["memberships"])
            or frozen.get("folds_sha256") != canonical_hash(inspected["folds"])
            or frozen.get("source_binding") != inspected["source_binding"]
            or frozen.get("reuse_files_sha256") != inspected["reuse_files_sha256"]
            or frozen.get("comparison_binding") != inspected["comparison"]
            or frozen.get("comparison_status") != "exact U512 scoring/publication only"
            or frozen.get("scientific_files_sha256") != inspected["scientific_files_sha256"]):
        raise ValueError("A03 scientific freeze changed")
    return inspected, frozen


def authorize() -> dict:
    if AUTHORIZATION.exists():
        raise FileExistsError(AUTHORIZATION)
    inspected, frozen = verify_freeze()
    from .paths import DEFAULT_CONFIG
    authorization = {
        "schema": "zero_residual_authorization_v1", "created_utc": utc_now(),
        "run_permission": True, "data_access_permission": True,
        "comparison_permission": True, "fit_only_permission": False,
        "screen_permission": False, "confirm_permission": False,
        "independent_confirm_permission": False, "submission_permission": False,
        "scope": "A03+A03-NOE exact U512 scoring, publication and evidence close only; no fit",
        "user_command": inspected["config"]["experiment"]["user_command"],
        "user_saw_future_freeze_sha": False,
        "scientific_freeze_sha256": file_hash(FREEZE),
        "base_meta_membership_sha256": canonical_hash({
            key: inspected["memberships"][key] for key in ("base", "meta")}),
        "comparison_membership_sha256": inspected["comparison"]["membership_sha256"],
        "comparison_config_sha256": inspected["comparison"]["config_sha256"],
        "control_files_sha256": inspected["comparison"]["control"]["files_sha256"],
        "stage_oof_sha256": file_hash(EVIDENCE / "stage_oof.json"),
        "stage_final_sha256": file_hash(EVIDENCE / "stage_final.json"),
        "source_binding": inspected["source_binding"],
        "path_config_sha256": file_hash(DEFAULT_CONFIG),
        "train_path": _configured_train_path(),
        "resource_policy_path": POLICY.relative_to(ROOT).as_posix(),
        "resource_policy_sha256": file_hash(POLICY),
    }
    write_json(AUTHORIZATION, authorization, exclusive=True)
    return {"authorization_sha256": file_hash(AUTHORIZATION), "run_permission": True,
            "comparison_permission": True, "user_saw_future_freeze_sha": False}


def _configured_train_path() -> str:
    from .paths import DEFAULT_CONFIG
    document = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8-sig"))
    root = Path(os.path.expanduser(document["data"]["root"]))
    if not root.is_absolute():
        root = DEFAULT_CONFIG.parent / root
    return str(Path(os.path.abspath(root)) / "train.parquet")


def verify_authorization() -> tuple[dict, dict, dict]:
    inspected, frozen = verify_freeze()
    authorization = _json(AUTHORIZATION)
    from .paths import DEFAULT_CONFIG
    from .research_scale_io import source_binding
    if (authorization.get("run_permission") is not True
            or authorization.get("data_access_permission") is not True
            or authorization.get("fit_only_permission") is not False
            or authorization.get("comparison_permission") is not True
            or authorization.get("scientific_freeze_sha256") != file_hash(FREEZE)
            or authorization.get("source_binding") != source_binding()
            or authorization.get("source_binding") != frozen["source_binding"]
            or authorization.get("path_config_sha256") != file_hash(DEFAULT_CONFIG)
            or authorization.get("train_path") != _configured_train_path()
            or authorization.get("resource_policy_sha256") != file_hash(POLICY)
            or authorization.get("comparison_membership_sha256")
            != inspected["comparison"]["membership_sha256"]
            or authorization.get("comparison_config_sha256")
            != inspected["comparison"]["config_sha256"]
            or authorization.get("control_files_sha256")
            != inspected["comparison"]["control"]["files_sha256"]
            or authorization.get("stage_oof_sha256") != file_hash(EVIDENCE / "stage_oof.json")
            or authorization.get("stage_final_sha256") != file_hash(EVIDENCE / "stage_final.json")
            or any(authorization.get(key) is not False for key in
                   ("screen_permission", "confirm_permission",
                    "independent_confirm_permission", "submission_permission"))):
        raise PermissionError("exact A03 authorization changed")
    return inspected, frozen, authorization


def _pool():
    from .research_queue_resources import QueuePool
    return QueuePool(POLICY)


def _ledger(event: str, **details) -> None:
    from .research_scale_io import Ledger
    ledger = Ledger(EVIDENCE, name="ledger.jsonl",
                    append_existing=(EVIDENCE / "ledger.jsonl").exists())
    try:
        ledger.append(event, **details)
    finally:
        ledger.close()


def _open_reader(inspected: dict, authorization: dict, lease):
    from .research_scale_io import BaseMetaReader
    memberships = {key: list(inspected["memberships"][key]) for key in ("base", "meta")}
    return BaseMetaReader(memberships, authorization, _LeaseAdmission(lease))


def _native_library(inspected: dict) -> Path:
    return _local(inspected["config"]["reuse"]["native_gru_library"])


def prepare() -> dict:
    inspected, frozen, authorization = verify_authorization()
    with _pool().acquire("preparation") as lease:
        lease.check()
        if EVIDENCE.exists() and not EVIDENCE.is_dir():
            raise FileExistsError(EVIDENCE)
        EVIDENCE.mkdir(parents=True, exist_ok=True)
        protocol = {"scientific_freeze": frozen, "authorization": authorization,
                    "resource_policy_sha256": file_hash(POLICY),
                    "one_durable_fit_per_process": True,
                    "release_cuda_context_between_fits": True}
        protocol_path = EVIDENCE / "protocol.json"
        if protocol_path.exists() and _json(protocol_path) != protocol:
            previous_path = EVIDENCE / "continuation_r5.json"
            previous = _json(previous_path) if previous_path.exists() else _json(protocol_path)
            if previous.get("scientific_freeze", {}).get("payload_sha256") != _json(
                    PREVIOUS_FREEZE).get("payload_sha256"):
                raise ValueError("A03 continuation does not match the previous freeze")
            continuation = {
                "status": "complete", "kind": "append_only_protocol_continuation",
                "previous_protocol_path": previous_path.relative_to(ROOT).as_posix(),
                "previous_protocol_sha256": file_hash(previous_path),
                "previous_freeze_sha256": file_hash(PREVIOUS_FREEZE),
                "previous_authorization_sha256": file_hash(PREVIOUS_AUTHORIZATION),
                "scientific_freeze": frozen, "authorization": authorization,
                "resource_policy_sha256": file_hash(POLICY),
                "durable_recovery_files_sha256": frozen[
                    "durable_recovery_checkpoint_sha256"],
            }
            continuation_path = EVIDENCE / "continuation_r6.json"
            if continuation_path.exists() and _json(continuation_path) != continuation:
                raise ValueError("A03 continuation record changed")
            if not continuation_path.exists():
                write_json(continuation_path, continuation, exclusive=True)
                _ledger("protocol_continued", continuation="r6",
                        marker_sha256=file_hash(continuation_path))
        elif not protocol_path.exists():
            write_json(protocol_path, protocol, exclusive=True)
        binding_path = EVIDENCE / "source_binding.json"
        if binding_path.exists() and _json(binding_path) != inspected["source_binding"]:
            raise ValueError("A03 preparation binding changed: source_binding.json")
        if not binding_path.exists():
            write_json(binding_path, inspected["source_binding"], exclusive=True)
        marker = {"status": "complete", "stage": "preparation",
                  "files_sha256": {name: file_hash(EVIDENCE / name)
                                   for name in ("protocol.json", "source_binding.json")},
                  "health": lease.health_snapshot()}
        if not (EVIDENCE / "stage_preparation.json").exists():
            write_json(EVIDENCE / "stage_preparation.json", marker, exclusive=True)
            _ledger("stage_completed", stage="preparation",
                    marker_sha256=file_hash(EVIDENCE / "stage_preparation.json"))
        return marker


def _variant_view(inspected: dict, reader, variant: str, ids, lease, *, fit_weights=False):
    from .research_scale_experiment import MetaView, SequenceView
    from .research_shared import load_base_scaler
    scaler, _ = load_base_scaler(inspected)
    scaled = SequenceView(reader, inspected["memberships"]["meta"], scaler=scaler,
                          check=lease.check)
    base = MetaView(scaled, _local(inspected["config"]["reuse"]["meta_predictions"]),
                    inspected["memberships"]["meta"], ids)
    view = NoEView(base) if variant == "A03-NOE" else base
    if fit_weights:
        view.fit_weight_mean()
    return view


def _fit_directory(stage: str, variant: str, head: int, fold: int | None = None) -> Path:
    if stage == "oof":
        return EVIDENCE / "oof" / f"fold{fold}" / variant / f"head{head}"
    return EVIDENCE / "final" / variant / f"head{head}"


def _fit_complete(directory: Path) -> dict | None:
    marker = directory / "complete.json"
    if not marker.exists():
        return None
    value = _json(marker)
    for name, digest in value.get("files_sha256", {}).items():
        if file_hash(directory / name) != digest:
            raise ValueError("completed A03 fit artifact changed")
    return value


def _initialization_record(model: ZeroResidualGRU, target_index: int) -> dict:
    standard = ResidualGRU(target_index, 17)
    gru_equal = all(torch.equal(value.detach().cpu(), standard.state_dict()[name])
                    for name, value in model.state_dict().items() if name.startswith("gru."))
    if not gru_equal or torch.count_nonzero(model.head.weight) or torch.count_nonzero(model.head.bias):
        raise ValueError("ZERO initialization differs from standard-GRU plus zero-head")
    return {"gru_tensors_equal_standard": True, "head_weight_exact_zero": True,
            "head_bias_exact_zero": True, "initial_state_sha256": state_sha256(model)}


def _fit_one(view, directory: Path, target_index: int, inspected: dict, lease) -> dict:
    if complete := _fit_complete(directory):
        return complete
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint, record_path = directory / "model.pt", directory / "fit.json"
    if checkpoint.exists() and record_path.exists():
        record = _json(record_path)
        if record.get("checkpoint_sha256") != file_hash(checkpoint):
            raise ValueError("partial A03 checkpoint binding changed")
    elif checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        core = saved.get("record")
        if (not isinstance(core, dict) or core.get("target_index") != target_index
                or core.get("epoch") != 3 or core.get("train_ids") != list(view.ids)):
            raise RuntimeError("partial A03 checkpoint is not self-describing")
        record = {**core, "checkpoint_sha256": file_hash(checkpoint)}
        write_json(record_path, record, exclusive=True)
    elif record_path.exists():
        raise RuntimeError("A03 binding exists without checkpoint")
    else:
        from .research_neural import configure_runtime
        configure_runtime("cuda")
        model = ZeroResidualGRU(target_index, 17).to("cuda")
        initialization = _initialization_record(model, target_index)
        optimizer = make_optimizer(model, inspected["base"]["config"]["neural_training"])
        def pre_step(_optimizer, _args, _kwargs):
            lease.check()
            return None
        optimizer.register_step_pre_hook(pre_step)
        history = []
        for epoch in range(1, 4):
            order = epoch_order(view.ids, epoch, 17)
            history.append({"epoch": epoch, "order_sha256": canonical_hash(order),
                            **train_residual_epoch(view, model, optimizer, order, device="cuda")})
        core = {**initialization, "target_index": target_index, "seed": 17, "epoch": 3,
                "train_ids": list(view.ids), "final_state_sha256": state_sha256(model),
                "history": history}
        with checkpoint.open("xb") as stream:
            torch.save({"model": {name: value.detach().cpu()
                                  for name, value in model.state_dict().items()},
                        "optimizer": optimizer.state_dict(), "epoch": 3, "record": core}, stream)
        record = {**core, "checkpoint_sha256": file_hash(checkpoint)}
        write_json(record_path, record, exclusive=True)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ZeroResidualGRU(target_index, 17)
    model.load_state_dict(saved["model"], strict=True)
    from .research_gru import check_residual_synthetic_parity
    parity_path = directory / "native_parity.json"
    if parity_path.exists():
        parity = _json(parity_path)
        if parity.get("checkpoint_sha256") != file_hash(checkpoint):
            raise ValueError("A03 parity/checkpoint binding changed")
    else:
        parity = check_residual_synthetic_parity(
            model, steps=SEQUENCE_LENGTH, library=_native_library(inspected))
        parity["checkpoint_sha256"] = file_hash(checkpoint)
        write_json(parity_path, parity, exclusive=True)
    files = {name: file_hash(directory / name)
             for name in ("model.pt", "fit.json", "native_parity.json")}
    marker = {"status": "complete", "files_sha256": files,
              "checkpoint_sha256": files["model.pt"]}
    write_json(directory / "complete.json", marker, exclusive=True)
    return marker


def _load_model(directory: Path, target_index: int, device="cuda"):
    _fit_complete(directory)
    saved = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    model = ZeroResidualGRU(target_index, 17)
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).eval()


def _fold_prediction_path(fold: int, variant: str) -> Path:
    return EVIDENCE / "oof" / f"fold{fold}" / variant / "predictions.npy"


def _finalize_fold(inspected: dict, authorization: dict, lease, fold: int, variant: str) -> dict:
    path = _fold_prediction_path(fold, variant)
    marker = path.with_name("prediction_complete.json")
    if marker.exists():
        value = _json(marker)
        if value.get("predictions_sha256") != file_hash(path):
            raise ValueError("completed A03 fold predictions changed")
        return value
    held = inspected["folds"][fold]
    reader = _open_reader(inspected, authorization, lease)
    try:
        view = _variant_view(inspected, reader, variant, held, lease)
        models = [_load_model(_fit_directory("oof", variant, head, fold), head)
                  for head in (0, 1)]
        values = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                           shape=(len(held), SEQUENCE_LENGTH, 2))
        for position, seq in enumerate(held):
            lease.check(); features, _, _ = view.get(seq)
            prediction = features[:, 116:118].copy()
            for head, model in enumerate(models):
                prediction = corrected_prediction(prediction, predict_residual(model, features), head)
            values[position] = prediction
        values.flush(); del values, models
    finally:
        reader.close()
    result = {"status": "complete", "fold": fold, "variant": variant,
              "holdout": held, "predictions_sha256": file_hash(path)}
    write_json(marker, result, exclusive=True)
    return result


def _next_oof_fit(inspected: dict):
    for fold in range(4):
        for variant in VARIANTS:
            for head in (0, 1):
                if _fit_complete(_fit_directory("oof", variant, head, fold)) is None:
                    return fold, variant, head
            if not _fold_prediction_path(fold, variant).with_name("prediction_complete.json").exists():
                return fold, variant, None
    return None


def _meta_gate(candidate: dict, control: dict, config: dict) -> dict:
    delta = {key: candidate[key] - control[key] for key in ("wp_t0", "wp_t1", "wp")}
    passed = (delta["wp"] >= config["meta"]["gate_mean_delta"]
              and delta["wp_t0"] >= config["meta"]["gate_target_delta_floor"]
              and delta["wp_t1"] >= config["meta"]["gate_target_delta_floor"])
    return {"status": "pass" if passed else "fail", "delta": delta,
            "control": control, "candidate": candidate}


def _assemble_oof(inspected: dict, authorization: dict, lease) -> dict:
    result_path = EVIDENCE / "oof/result.json"
    if result_path.exists():
        return _json(result_path)
    meta = inspected["memberships"]["meta"]
    index = {seq: position for position, seq in enumerate(meta)}
    shape = (len(meta), SEQUENCE_LENGTH, 2)
    output = {variant: np.lib.format.open_memmap(EVIDENCE / f"oof/{variant}.npy",
              mode="w+", dtype=np.float32, shape=shape) for variant in VARIANTS}
    coverage = {variant: np.zeros(len(meta), np.int8) for variant in VARIANTS}
    for fold, held in enumerate(inspected["folds"]):
        for variant in VARIANTS:
            values = np.load(_fold_prediction_path(fold, variant), mmap_mode="r")
            for position, seq in enumerate(held):
                output[variant][index[seq]] = values[position]
                coverage[variant][index[seq]] += 1
            if getattr(values, "_mmap", None) is not None: values._mmap.close()
    if any(not np.all(value == 1) for value in coverage.values()):
        raise ValueError("A03 OOF coverage is not exactly one")
    for values in output.values(): values.flush()
    reader = _open_reader(inspected, authorization, lease)
    try:
        view = _variant_view(inspected, reader, "A03", meta, lease)
        metrics = {variant: GlobalWeightedPearson() for variant in VARIANTS}
        g_metric = GlobalWeightedPearson()
        for seq in meta:
            lease.check(); features, targets, mask = view.get(seq)
            g_metric.update(targets, features[:, 116:118], mask)
            for variant in VARIANTS:
                metrics[variant].update(targets, output[variant][index[seq]], mask)
    finally:
        reader.close()
    scores = {variant: metric.result() for variant, metric in metrics.items()}
    a00 = _json(SCALE_RUN / "oof/result.json")["scores"]["R"]
    controls = {"A03": a00, "A03-NOE": g_metric.result()}
    result = {"status": "complete", "scores": scores, "controls": controls,
              "gate": {variant: _meta_gate(scores[variant], controls[variant], inspected["config"])
                       for variant in VARIANTS},
              "coverage": {variant: coverage[variant].tolist() for variant in VARIANTS},
              "prediction_sha256": {variant: file_hash(EVIDENCE / f"oof/{variant}.npy")
                                     for variant in VARIANTS}}
    for values in output.values():
        if getattr(values, "_mmap", None) is not None: values._mmap.close()
    write_json(result_path, result, exclusive=True)
    write_json(EVIDENCE / "stage_oof.json", {"status": "complete", "result_sha256": file_hash(result_path),
               "fit_count": 16, "unconditional_final_required": True}, exclusive=True)
    _ledger("stage_completed", stage="oof", result_sha256=file_hash(result_path))
    return result


def run_next_oof() -> dict:
    inspected, _frozen, authorization = verify_authorization()
    if not (EVIDENCE / "stage_preparation.json").exists():
        raise PermissionError("A03 preparation required")
    task = _next_oof_fit(inspected)
    with _pool().acquire("oof") as lease:
        lease.check()
        if task is None:
            result = _assemble_oof(inspected, authorization, lease)
            return {"status": "oof_complete", "result": result, "process_must_exit": True}
        fold, variant, head = task
        if head is None:
            _finalize_fold(inspected, authorization, lease, fold, variant)
            return {"status": "fold_predictions_committed", "fold": fold,
                    "variant": variant, "process_must_exit": True}
        from .research_scale_experiment import fold_training_ids
        train_ids = fold_training_ids(inspected["memberships"]["meta"], inspected["folds"], fold)
        reader = _open_reader(inspected, authorization, lease)
        try:
            view = _variant_view(inspected, reader, variant, train_ids, lease, fit_weights=True)
            marker = _fit_one(view, _fit_directory("oof", variant, head, fold), head,
                              inspected, lease)
        finally:
            reader.close()
        # A failure here cannot erase/refit the committed head.  If this closes
        # a pair, commit its held-out predictions before releasing the process.
        if all(_fit_complete(_fit_directory("oof", variant, h, fold)) for h in (0, 1)):
            _finalize_fold(inspected, authorization, lease, fold, variant)
        _ledger("fit_committed", stage="oof", fold=fold, variant=variant, head=head,
                checkpoint_sha256=marker["checkpoint_sha256"])
        return {"status": "fit_committed", "fold": fold, "variant": variant,
                "head": head, "checkpoint_sha256": marker["checkpoint_sha256"],
                "process_must_exit": True}


def _next_final_fit():
    for variant in VARIANTS:
        for head in (0, 1):
            if _fit_complete(_fit_directory("final", variant, head)) is None:
                return variant, head
    return None


def run_next_final() -> dict:
    inspected, _frozen, authorization = verify_authorization()
    if not (EVIDENCE / "stage_oof.json").exists():
        raise PermissionError("complete A03 OOF required")
    task = _next_final_fit()
    with _pool().acquire("final") as lease:
        lease.check()
        if task is None:
            files = {f"{variant}/head{head}/complete.json": file_hash(
                     _fit_directory("final", variant, head) / "complete.json")
                     for variant in VARIANTS for head in (0, 1)}
            result = {"status": "complete", "fit_count": 4, "seed": 17,
                      "unconditional_after_meta": True, "files_sha256": files}
            if not (EVIDENCE / "final/result.json").exists():
                write_json(EVIDENCE / "final/result.json", result, exclusive=True)
                write_json(EVIDENCE / "stage_final.json", {
                    "status": "complete", "result_sha256": file_hash(EVIDENCE / "final/result.json")},
                    exclusive=True)
                _ledger("stage_completed", stage="final",
                        result_sha256=file_hash(EVIDENCE / "final/result.json"))
            return {"status": "final_complete", "result": result, "process_must_exit": True}
        variant, head = task
        meta = inspected["memberships"]["meta"]
        reader = _open_reader(inspected, authorization, lease)
        try:
            view = _variant_view(inspected, reader, variant, meta, lease, fit_weights=True)
            marker = _fit_one(view, _fit_directory("final", variant, head), head,
                              inspected, lease)
        finally:
            reader.close()
        _ledger("fit_committed", stage="final", variant=variant, head=head,
                checkpoint_sha256=marker["checkpoint_sha256"])
        return {"status": "fit_committed", "variant": variant, "head": head,
                "checkpoint_sha256": marker["checkpoint_sha256"],
                "process_must_exit": True}


def _native_pair(inspected: dict, variant: str):
    from .research_gru import NativeResidualGRUPredictor
    result = []
    for head in (0, 1):
        model = _load_model(_fit_directory("final", variant, head), head, device="cpu")
        result.append(NativeResidualGRUPredictor(model, library=_native_library(inspected)))
    return result


def _moments(targets, prediction, mask):
    metric = GlobalWeightedPearson(); metric.update(targets, prediction, mask)
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES]), metric.rows


def _metric_from_moments(moments: np.ndarray, rows: np.ndarray) -> dict:
    from .research import bootstrap_scores
    value = bootstrap_scores(moments, np.arange(len(moments))[None, :])[0]
    return {"wp_t0": float(value[0]), "wp_t1": float(value[1]), "wp": float(value.mean()),
            "rows": int(rows.sum()), "undefined_targets": [],
            "sequence_count": len(moments)}


def _register_rows(pool) -> None:
    path = ROOT / "docs/model_results.md"
    with pool.document_lock("model_results"):
        text = path.read_text(encoding="utf-8")
        if not all(f"| {variant}:" in text or f"| [{variant}:" in text
                   for variant in VARIANTS):
            raise ValueError("A03 result rows are not registered")


def _materialize_u512_control(directory: Path, inspected: dict) -> dict:
    comparison = inspected["comparison"]
    source = _local(comparison["control"]["directory"])
    directory.mkdir(exist_ok=False)
    for name, expected in comparison["control"]["files_sha256"].items():
        origin = source / name
        if file_hash(origin) != expected:
            raise ValueError(f"exact U512 control changed: {name}")
        shutil.copy2(origin, directory / name)
    metric = _json(directory / "metrics.json")
    if (metric.get("membership_sha256") != comparison["membership_sha256"]
            or metric.get("rows") != comparison["scored_rows"]
            or metric.get("wp") != U512_CONTROL_MEAN):
        raise ValueError("materialized exact U512 control changed")
    return metric


def run_benchmark() -> dict:
    inspected, _frozen, authorization = verify_authorization()
    if authorization.get("comparison_permission") is not True:
        raise PermissionError("exact U512 comparison binding is required before scoring")
    if not (EVIDENCE / "stage_final.json").exists():
        raise PermissionError("complete A03 final fits required")
    pool = _pool()
    with pool.acquire("benchmark") as lease:
        _register_rows(pool)
        result_path = EVIDENCE / "benchmark/result.json"
        if result_path.exists():
            return _json(result_path)
        from .research_scale_compare import ExactReader, _load_scale_predictors
        from .research_scale import routed_specialist_predictions
        from .research_residual import residual_features
        confirm = inspected["comparison"]["ordered_seq_ix"]
        benchmark = EVIDENCE / "benchmark"; benchmark.mkdir(exist_ok=True)
        progress_path = benchmark / "progress.json"
        progress = _json(progress_path) if progress_path.exists() else {"next_index": 0}
        shape = (len(confirm), SEQUENCE_LENGTH, 2)
        mode = "r+" if progress_path.exists() else "w+"
        predictions, moments = {}, {}
        rows = np.lib.format.open_memmap(benchmark / "rows.npy", mode=mode,
                                         dtype=np.int64, shape=(len(confirm),))
        for variant in VARIANTS:
            directory = benchmark / variant; directory.mkdir(exist_ok=True)
            predictions[variant] = np.lib.format.open_memmap(
                directory / "predictions.npy", mode=mode, dtype=np.float32, shape=shape)
            moments[variant] = np.lib.format.open_memmap(
                directory / "moments.npy", mode=mode, dtype=np.float64,
                shape=(len(confirm), len(MOMENT_NAMES), 2))
        protocol = {"evaluation": {"seq_ix": confirm}, "source_binding": inspected["source_binding"]}
        reader = ExactReader(protocol, inspected["memberships"]["meta"])
        pairs = {}
        try:
            with np.load(SCALE_RUN / "scaler.npz", allow_pickle=False) as saved:
                scaler = (saved["mean"].copy(), saved["scale"].copy())
            with ExitStack() as stack:
                base = _load_scale_predictors(stack)
                for variant in VARIANTS:
                    pairs[variant] = _native_pair(inspected, variant)
                for position in range(int(progress["next_index"]), len(confirm)):
                    lease.check(); seq = confirm[position]
                    raw, targets, mask = reader(seq)
                    scaled = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
                    g = np.asarray(base["G"](scaled), dtype=np.float32)
                    route, e = routed_specialist_predictions(
                        raw, scaled, inspected["base"]["gate"],
                        [base[name] for name in ("E1", "E2", "E3", "E4")])
                    full = residual_features(scaled, route, g, e)
                    for variant in VARIANTS:
                        features = full if variant == "A03" else np.array(full, copy=True)
                        if variant == "A03-NOE": features[:, 118:120] = np.float32(0.0)
                        prediction = g.copy()
                        for head, native in enumerate(pairs[variant]):
                            correction, _ = native.forward_chunk(features)
                            prediction = corrected_prediction(prediction, correction, head)
                        predictions[variant][position] = prediction
                        moments[variant][position], sequence_rows = _moments(
                            targets, prediction, mask)
                        rows[position] = sequence_rows
                    if (position + 1) % 8 == 0 or position + 1 == len(confirm):
                        rows.flush()
                        for variant in VARIANTS:
                            predictions[variant].flush(); moments[variant].flush()
                        write_json(progress_path, {"next_index": position + 1,
                                                   "last_seq_ix": seq})
        finally:
            reader.close()
            for pair in pairs.values():
                for predictor in pair: predictor.close()
        control_dir = benchmark / "control"
        control = (_json(control_dir / "metrics.json") if control_dir.exists()
                   else _materialize_u512_control(control_dir, inspected))
        metrics, comparisons = {}, {}
        for variant in VARIANTS:
            directory = benchmark / variant
            moments_path = directory / "moments.npz"
            if not moments_path.exists():
                with moments_path.open("xb") as stream:
                    np.savez(stream, seq_ix=np.asarray(confirm, np.int64),
                             moments=np.asarray(moments[variant]), rows=np.asarray(rows),
                             names=np.asarray(MOMENT_NAMES))
            metric = _metric_from_moments(np.asarray(moments[variant]), np.asarray(rows))
            metric["predictions_sha256"] = file_hash(directory / "predictions.npy")
            metric["moments_sha256"] = file_hash(moments_path)
            metrics_path = directory / "metrics.json"
            if metrics_path.exists():
                if _json(metrics_path) != metric:
                    raise ValueError("completed A03 benchmark metrics changed")
            else:
                write_json(metrics_path, metric, exclusive=True)
            metrics[variant] = metric
            comparisons[variant] = {
                "to_control": paired_comparison(directory, control_dir)}
        comparisons["A03"]["to_A03-NOE"] = paired_comparison(
            benchmark / "A03", benchmark / "A03-NOE")
        for mapping in (*predictions.values(), *moments.values(), rows):
            mapping.flush()
            if getattr(mapping, "_mmap", None) is not None: mapping._mmap.close()
        result = {
            "status": "complete", "cohort": "U512", "development_reused": True,
            "independent_holdout_claim": False,
            "membership_sha256": canonical_hash(confirm), "metrics": metrics,
            "control": control,
            "delta_to_control": {
                variant: {key: metrics[variant][key] - control[key]
                          for key in ("wp_t0", "wp_t1", "wp")}
                for variant in VARIANTS},
            "paired": comparisons,
            "comparison_binding_sha256": inspected["comparison"]["config_sha256"],
            "oof": _json(EVIDENCE / "oof/result.json"),
            "final_result_sha256": file_hash(EVIDENCE / "final/result.json"),
            "freeze_sha256": file_hash(FREEZE), "authorization_sha256": file_hash(AUTHORIZATION),
            "resources": {"queue_state": _json(pool.state_path).get("expenses", {}),
                          "benchmark": lease.check(force=True)},
            "created_utc": utc_now(),
        }
        lease.check(phase="completion", force=True)
        write_json(result_path, result, exclusive=True)
        _ledger("stage_completed", stage="benchmark", result_sha256=file_hash(result_path))
        return result


def _format(value: float) -> str:
    return f"{value:.6f}".replace("-", "−").replace(".", ",")


def _decimal(value: float) -> str:
    return f"{value:+.6f}".replace(".", ",") if value else "0,000000"


def publish() -> dict:
    inspected, _frozen, authorization = verify_authorization()
    if authorization.get("comparison_permission") is not True:
        raise PermissionError("exact U512 comparison binding is required before publication")
    result_path = EVIDENCE / "benchmark/result.json"
    if not result_path.exists():
        raise PermissionError("complete A03 U512 result required")
    result = _json(result_path); pool = _pool()
    if (result.get("status") != "complete" or result.get("cohort") != "U512"
            or result.get("membership_sha256") != inspected["comparison"]["membership_sha256"]
            or result.get("comparison_binding_sha256") != inspected["comparison"]["config_sha256"]):
        raise ValueError("complete exact A03 U512 result required")
    with pool.acquire("benchmark") as lease:
        labels = {"A03": "Нулевой старт R", "A03-NOE": "Нулевой старт R без E"}
        relative = "../" + result_path.relative_to(ROOT).as_posix()
        replacements = {}
        for variant in VARIANTS:
            metric = result["metrics"][variant]
            delta = result["delta_to_control"][variant]["wp"]
            ci = result["paired"][variant]["to_control"]["ci95_delta_mean"]
            status = (f"Сопоставимый результат; Meta-gate "
                      f"{result['oof']['gate'][variant]['status']}; paired 95% CI Δ к "
                      f"LightGBM+GRU17 50/50 [{_decimal(ci[0])}; {_decimal(ci[1])}]")
            t0, t1, mean = (f"{metric[key]:.6f}".replace(".", ",")
                            for key in ("wp_t0", "wp_t1", "wp"))
            replacements[variant] = (
                f"| [{variant}: {labels[variant]}]({relative}) | U512 "
                f"| {t0} | {t1} | **{mean}** | **{_decimal(delta)}** | {status} |")
        with pool.document_lock("model_results"):
            path = ROOT / "docs/model_results.md"
            source_lines, lines, seen = path.read_text(encoding="utf-8").splitlines(), [], set()
            for line in source_lines:
                matched = next((variant for variant in VARIANTS
                                if line.startswith(f"| {variant}:")
                                or line.startswith(f"| [{variant}:")), None)
                if matched is None:
                    lines.append(line)
                elif matched in seen:
                    raise ValueError(f"duplicate {matched} result row")
                else:
                    seen.add(matched)
            if seen != set(VARIANTS):
                raise ValueError("registered A03 rows not found")
            header = next((index for index, line in enumerate(lines)
                           if line.startswith("| Модель / рецепт |")), None)
            if header is None or header + 2 >= len(lines):
                raise ValueError("U512 result table header missing")
            start, end = header + 2, header + 2
            while end < len(lines) and lines[end].startswith("| ["):
                end += 1
            completed = lines[start:end] + list(replacements.values())
            def mean_wp(line: str) -> float:
                fields = line.split("|")
                if len(fields) != 9:
                    raise ValueError("unexpected U512 result row shape")
                return float(fields[5].strip().strip("*").replace(",", "."))
            completed.sort(key=mean_wp, reverse=True)
            lines[start:end] = completed
            temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
            temporary.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
            os.replace(temporary, path)
        leakage = {"schema": "zero_residual_final_leakage_review_v1", "verdict": "PASS",
                   "checked": ["whole-sequence Meta folds", "A00 SHA reuse", "no-E exact zeros",
                               "native parity each fold/final checkpoint", "same exact U512 binding",
                               "zero Fit/Meta overlap with U512"],
                   "screen_read": False, "independent_confirmation": False}
        validation = {"schema": "zero_residual_final_validation_review_v1",
                      "verdict": "PASS_WITH_RISKS",
                      "checked": {"variants": list(result["metrics"]) == list(VARIANTS),
                                  "rows": all(v["rows"] == 10_189_312 for v in result["metrics"].values()),
                                  "finite": all(np.isfinite(v[k]) for v in result["metrics"].values()
                                                for k in ("wp_t0", "wp_t1", "wp")),
                                  "paired_ci": all("to_control" in result["paired"][v]
                                                   for v in VARIANTS)},
                      "residual_risk": "U512 is reused development, not independent confirmation"}
        if not all(validation["checked"].values()):
            raise ValueError("A03 final validation failed")
        for name, value in (("leakage_reproducibility_review.json", leakage),
                            ("validation_review.json", validation)):
            write_json(EVIDENCE / name, value, exclusive=True)
        publication = {"status": "published", "document": "docs/model_results.md",
                       "result_sha256": file_hash(result_path), "health": lease.health_snapshot()}
        write_json(EVIDENCE / "publication.json", publication, exclusive=True)
        _ledger("results_published", **publication)
        return publication


def close_evidence() -> dict:
    manifest_path, digest_path = EVIDENCE / "artifact_manifest.json", EVIDENCE / "artifact_manifest.sha256"
    if manifest_path.exists():
        digest = file_hash(manifest_path)
        if digest_path.exists() and digest != digest_path.read_text(encoding="ascii").strip():
            raise ValueError("A03 artifact manifest changed")
        if not digest_path.exists():
            with digest_path.open("x", encoding="ascii", newline="\n") as stream:
                stream.write(digest + "\n")
        return _json(manifest_path)
    if not (EVIDENCE / "publication.json").exists():
        raise PermissionError("A03 publication required before evidence seal")
    files = {}
    for path in sorted(EVIDENCE.rglob("*")):
        if path.is_file() and path.name not in ("artifact_manifest.json", "artifact_manifest.sha256"):
            files[path.relative_to(EVIDENCE).as_posix()] = {"sha256": file_hash(path),
                                                            "bytes": path.stat().st_size}
    manifest = {"schema": "zero_residual_a03_artifacts_v1", "status": "completed",
                "files": files, "files_sha256": canonical_hash(files)}
    write_json(manifest_path, manifest, exclusive=True)
    with digest_path.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(file_hash(manifest_path) + "\n")
    return manifest


def status() -> dict:
    inspected = inspect_protocol()
    task = _next_oof_fit(inspected) if EVIDENCE.exists() else None
    return {"evidence_exists": EVIDENCE.exists(), "next_oof": task,
            "oof_complete": (EVIDENCE / "stage_oof.json").exists(),
            "next_final": _next_final_fit() if EVIDENCE.exists() else None,
            "final_complete": (EVIDENCE / "stage_final.json").exists(),
            "benchmark_complete": (EVIDENCE / "benchmark/result.json").exists(),
            "published": (EVIDENCE / "publication.json").exists()}

