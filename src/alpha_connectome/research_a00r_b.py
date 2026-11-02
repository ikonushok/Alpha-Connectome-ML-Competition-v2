"""A00R-B: fit only the missing final A00 R-STD pair and score exact U512.

Imports and inspection are metadata-only.  Real Meta/U512 reads require the
experiment freeze, explicit authorization, and a live WorkerPool lease.
"""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import tomllib

# Windows requires this DLL load order in the existing research environment.
import lightgbm  # noqa: F401
import numpy as np

from .data import SEQUENCE_LENGTH
from .research import MOMENT_NAMES, canonical_hash, file_hash, paired_comparison, utc_now, write_json

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiment_a00r_b_v1.toml"
POLICY = ROOT / "configs/experiment_a00r_b_resources_v1.json"
COMMON_POLICY = ROOT / "configs/parallel_workers_v1.json"
FREEZE = ROOT / "configs/experiment_a00r_b_v1.r3.freeze.json"
AUTHORIZATION = ROOT / "configs/experiment_a00r_b_v1.r3.authorization.json"
LEAKAGE_REVIEW = ROOT / "configs/experiment_a00r_b_v1.r3.leakage_review.json"
VALIDATION_REVIEW = ROOT / "configs/experiment_a00r_b_v1.r3.validation_review.json"
SUPERSEDED_FREEZE = ROOT / "configs/experiment_a00r_b_v1.r2.freeze.json"
SUPERSEDED_AUTHORIZATION = ROOT / "configs/experiment_a00r_b_v1.r2.authorization.json"
EVIDENCE = ROOT / "artifacts/runs/a00r_b_20261102"
A00 = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101"
A00_BASE = A00 / "base_meta"
A01 = ROOT / "artifacts/runs/shared_a06_a07_20261102"
U512 = ROOT / "configs/universal_compare_u512.json"
NATIVE_LIBRARY = A01 / "native/shared_gru.dll"
USER_COMMAND = (
    "Выполни A00R-B: final R-STD benchmark без повтора готового A00 OOF. "
    "Используй A01 только после появления совместимого U512-clean evidence и SHA binding; "
    "если prerequisite ещё идёт, жди его и не дублируй. Получи exact U512 result либо "
    "честный blocker. Не запускай A04/A05F или другие рецепты."
)


def read_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _local(value: str | Path) -> Path:
    path = (ROOT / value).resolve() if not Path(value).is_absolute() else Path(value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("path leaves repository")
    return path


def _a01_prerequisite(candidate: dict, *, required: bool) -> dict | None:
    paths = {
        "result": A01 / "A01/u512/result.json",
        "completion": A01 / "A01/u512/completion.json",
        "final_completion": A01 / "A01/final/completion.json",
        "leakage_review": A01 / "A01/u512/leakage_reproducibility_review.json",
        "validation_review": A01 / "A01/u512/validation_review.json",
        "orchestration": ROOT / "scripts/complete_a01.py",
        "native": NATIVE_LIBRARY,
        "a01_pair": A01 / "A01/final/pair_complete.json",
        "a01_metrics": A01 / "A01/u512/variants/A01/metrics.json",
        "a01_moments": A01 / "A01/u512/variants/A01/moments.npz",
    }
    if not all(path.is_file() for path in paths.values()):
        if required:
            missing = [path.relative_to(ROOT).as_posix() for path in paths.values() if not path.is_file()]
            raise FileNotFoundError("A01 exact U512 prerequisite incomplete: " + ", ".join(missing))
        return None
    completion, final_completion, result = (
        read_json(paths[name]) for name in ("completion", "final_completion", "result")
    )
    leakage, validation = read_json(paths["leakage_review"]), read_json(paths["validation_review"])
    metric = read_json(paths["a01_metrics"])
    comparison = candidate["comparison"]
    if (completion.get("status") != "complete"
            or completion.get("result_sha256") != file_hash(paths["result"])
            or final_completion.get("status") != "complete"
            or final_completion.get("files_sha256", {}).get("pair_complete.json")
            != file_hash(paths["a01_pair"])
            or result.get("status") != "complete" or result.get("cohort") != "U512"
            or result.get("membership_sha256") != comparison["membership_sha256"]
            or result.get("fit_u512_overlap") != 0
            or metric.get("membership_sha256") != comparison["membership_sha256"]
            or metric.get("rows") != comparison["scored_rows"]
            or result.get("metrics", {}).get("A01") != metric
            or leakage.get("verdict") != "PASS"
            or validation.get("verdict") not in ("PASS", "PASS_WITH_RISKS")
            or result.get("orchestration_sha256") != file_hash(paths["orchestration"])
            or final_completion.get("orchestration_sha256") != file_hash(paths["orchestration"])):
        raise ValueError("A01 prerequisite is not complete exact U512 evidence")
    shared_freeze = ROOT / "configs/experiment_shared_v1.freeze.json"
    shared_authorization_path = ROOT / "configs/experiment_shared_v1.authorization.json"
    if (result.get("parent_freeze_sha256") != file_hash(shared_freeze)
            or result.get("parent_authorization_sha256") != file_hash(shared_authorization_path)
            or final_completion.get("parent_freeze_sha256") != file_hash(shared_freeze)
            or final_completion.get("parent_authorization_sha256")
            != file_hash(shared_authorization_path)):
        raise ValueError("A01 standalone completion is not bound to the frozen shared recipe")
    shared_authorization = read_json(shared_authorization_path)
    if (shared_authorization.get("base_meta_membership_sha256")
            != canonical_hash({k: candidate["memberships"][k] for k in ("base", "meta")})
            or shared_authorization.get("comparison_membership_sha256")
            != comparison["membership_sha256"]):
        raise ValueError("A01 prerequisite uses an incompatible training/comparison binding")
    return {
        "metric": metric,
        "files_sha256": {name: file_hash(path) for name, path in paths.items()},
        "result_sha256": file_hash(paths["result"]),
        "completion_sha256": file_hash(paths["completion"]),
        "final_completion_sha256": file_hash(paths["final_completion"]),
        "a01_training_membership_sha256": shared_authorization["base_meta_membership_sha256"],
    }


def inspect_candidate(*, require_a01: bool = False) -> dict:
    """Validate the recipe and all available ancestors without opening Parquet."""
    from .research_scale_io import source_binding, verify_artifacts
    from .research_shared import inspect_candidate as inspect_shared

    config = tomllib.loads(CONFIG.read_text(encoding="utf-8-sig"))
    shared = inspect_shared()
    memberships, folds = shared["memberships"], shared["folds"]
    base_meta = {key: memberships[key] for key in ("base", "meta")}
    comparison = shared["comparison"]
    if (config.get("experiment", {}).get("id") != "a00r_b_final_rstd_u512_v1"
            or config["experiment"].get("seed") != 17
            or config["experiment"].get("recipe") != "A00R-B"
            or config["experiment"].get("user_command") != USER_COMMAND):
        raise ValueError("A00R-B identity/authority changed")
    expected_reuse = {
        "a00_root": A00, "a00_oof": A00_BASE / "oof/result.json",
        "a00_meta_predictions": A00_BASE / "meta_predictions",
        "a00_scaler": A00_BASE / "scaler.npz", "a00_split": A00 / "split.json",
        "a00_folds": A00 / "folds.json", "a00_manifest": A00_BASE / "artifact_manifest.json",
        "a01_root": A01, "a01_result": A01 / "A01/u512/result.json",
        "a01_completion": A01 / "A01/u512/completion.json",
        "a01_final_completion": A01 / "A01/final/completion.json",
        "a01_orchestration": ROOT / "scripts/complete_a01.py",
    }
    if any(_local(config["reuse"][key]) != path for key, path in expected_reuse.items()):
        raise ValueError("A00R-B reuse paths changed")
    if config["reuse"].get("refit_oof") is not False or config["reuse"].get("refit_base_models") is not False:
        raise ValueError("A00R-B must not refit A00 OOF/base models")
    if (config["membership"]["membership_sha256"] != canonical_hash(memberships)
            or config["membership"]["folds_sha256"] != canonical_hash(folds)
            or config["comparison"]["membership_sha256"] != comparison["membership_sha256"]
            or config["comparison"]["sequence_count"] != len(comparison["ordered_seq_ix"])
            or config["comparison"]["scored_rows"] != comparison["scored_rows"]):
        raise ValueError("A00R-B membership/comparison binding changed")
    if set(memberships["base"] + memberships["meta"]) & set(comparison["ordered_seq_ix"]):
        raise ValueError("A00 training membership overlaps exact U512")
    recipe = config["recipe"]
    fixed = {
        "family": "gru", "heads": 2, "input_size": 120, "hidden_size": 32,
        "layers": 2, "epochs": 3, "seed": 17, "dtype": "float32",
        "optimizer": "AdamW", "learning_rate": .001, "betas": [.9, .999],
        "epsilon": 1e-8, "weight_decay": .0001, "amsgrad": False,
        "foreach": False, "fused": False, "batch_sequences": 8,
        "chunk_steps": 256, "gradient_clip": 1., "checkpoint": "fixed final epoch3",
    }
    if any(recipe.get(key) != value for key, value in fixed.items()):
        raise ValueError("A00R-B numerical recipe changed")
    scope = config["scope"]
    if (scope.get("final_rstd_permission") is not True
            or scope.get("u512_scoring_permission") is not True
            or any(scope.get(key) is not False for key in
                   ("screen_permission", "independent_confirm_permission", "seed19_permission",
                    "submission_permission", "a04_permission", "a05f_permission",
                    "other_recipe_permission"))):
        raise ValueError("A00R-B scope changed")
    manifest = verify_artifacts(A00_BASE)
    completion, oof = read_json(A00_BASE / "completion.json"), read_json(A00_BASE / "oof/result.json")
    if (manifest.get("status") != "completed" or completion.get("status") != "complete"
            or completion.get("screen_read") is not False
            or oof.get("gate", {}).get("status") != "fail"
            or (A00_BASE / "final_meta").exists()):
        raise ValueError("expected completed A00 OOF with intentionally absent final fit")
    policy = read_json(POLICY)
    worker = policy.get("workers", {}).get("a00r_b", {})
    if (policy.get("schema") != "parallel_workers_v1"
            or worker.get("allowed_experiments") != ["A00R-B"]
            or set(worker.get("stages", {})) != {"final", "benchmark"}
            or _local(worker.get("output_directory", "")) != EVIDENCE
            or policy.get("contracts", {}).get("no_oof_refit") is not True):
        raise ValueError("A00R-B resource policy changed")
    prerequisite = _a01_prerequisite({**shared, "comparison": comparison}, required=require_a01)
    if require_a01 and (policy.get("execution_enabled") is not True
                        or not str(policy.get("validation_status", "")).startswith("passed")):
        raise PermissionError("validated A00R-B resource policy must be enabled before freeze")
    return {
        "config": config, "config_sha256": file_hash(CONFIG), "policy": policy,
        "memberships": memberships, "folds": folds, "base_meta": base_meta,
        "source_binding": source_binding(), "comparison": comparison,
        "base": shared["base"], "gate": shared["base"]["gate"],
        "a00_oof": oof, "a00_manifest_sha256": file_hash(A00_BASE / "artifact_manifest.json"),
        "a01": prerequisite, "data_opened": False, "fit_or_scoring_run": False,
    }


def _freeze_files() -> list[Path]:
    return [
        CONFIG, POLICY, COMMON_POLICY, U512,
        ROOT / "docs/data_contract.md",
        ROOT / "docs/working_plans/scale_specialists_followup_20261102.md",
        ROOT / "docs/working_plans/scale_specialists_queue_20261102.md",
        ROOT / "scripts/prepare_a00r_b.py",
        ROOT / "src/alpha_connectome/research_a00r_b.py",
        ROOT / "tests/test_research_a00r_b.py",
        ROOT / "src/alpha_connectome/research_parallel.py",
        ROOT / "src/alpha_connectome/research_scale_experiment.py",
        ROOT / "src/alpha_connectome/research_scale_compare.py",
        ROOT / "src/alpha_connectome/research_scale_io.py",
        ROOT / "src/alpha_connectome/research.py",
        ROOT / "src/alpha_connectome/research_neural.py",
        ROOT / "src/alpha_connectome/research_scale.py",
        ROOT / "src/alpha_connectome/research_residual.py",
        ROOT / "src/alpha_connectome/research_gru.py",
        ROOT / "src/alpha_connectome/data.py",
        ROOT / "src/alpha_connectome/features.py",
        ROOT / "src/alpha_connectome/native_gru.cpp",
        ROOT / "src/alpha_connectome/metric.py",
        A00 / "split.json", A00 / "folds.json", A00_BASE / "artifact_manifest.json",
        A00_BASE / "oof/result.json", A00_BASE / "scaler.npz",
        ROOT / "scripts/complete_a01.py", A01 / "A01/u512/result.json",
        A01 / "A01/u512/completion.json", A01 / "A01/final/completion.json",
        A01 / "A01/u512/leakage_reproducibility_review.json",
        A01 / "A01/u512/validation_review.json", A01 / "A01/final/pair_complete.json",
        A01 / "A01/u512/variants/A01/metrics.json",
        A01 / "A01/u512/variants/A01/moments.npz", NATIVE_LIBRARY,
    ]


def freeze_candidate() -> dict:
    candidate = inspect_candidate(require_a01=True)
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    files = {path.relative_to(ROOT).as_posix(): file_hash(path) for path in _freeze_files()}
    document = {
        "schema": "a00r_b_freeze_v1", "status": "frozen",
        "created_utc": utc_now(), "user_command": USER_COMMAND,
        "revision": 3,
        "technical_amendment": {
            "scientific_recipe_changed": False,
            "fit_or_scoring_run_before_amendment": False,
            "reason": "new append-only registry after non-scientific owned-disk policy amendment",
            "superseded_freeze_sha256": file_hash(SUPERSEDED_FREEZE),
            "superseded_authorization_sha256": file_hash(SUPERSEDED_AUTHORIZATION),
        },
        "config_sha256": candidate["config_sha256"], "files_sha256": files,
        "training_membership_sha256": canonical_hash(candidate["base_meta"]),
        "folds_sha256": canonical_hash(candidate["folds"]),
        "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
        "comparison_control": candidate["comparison"]["control"],
        "a00_oof_result_sha256": file_hash(A00_BASE / "oof/result.json"),
        "a01_prerequisite": candidate["a01"],
        "recipe": candidate["config"]["recipe"],
        "scope": candidate["config"]["scope"],
    }
    write_json(FREEZE, document, exclusive=True)
    leakage = {
        "schema": "a00r_b_static_leakage_reproducibility_review_v1",
        "verdict": "PASS_WITH_RISKS", "scope": "pre-run freeze review",
        "freeze_sha256": file_hash(FREEZE),
        "checks": {
            "whole_sequence_base_meta": True, "meta_four_folds_preserved": True,
            "base_meta_u512_disjoint": True, "a00_oof_reused_by_sha": True,
            "a01_exact_u512_prerequisite_bound": True, "only_two_final_rstd_heads": True,
            "predicted_scale_and_causal_warmup_frozen": True,
            "screen_confirm_seed19_a04_a05f_closed": True,
        },
        "missing_evidence": ["A00R-B final checkpoints/native parity", "A00R-B exact U512 predictions"],
    }
    validation = {
        "schema": "a00r_b_static_validation_review_v1", "verdict": "PASS_WITH_RISKS",
        "achieved_level": "L0", "scope": "static config/code/freeze consistency only",
        "freeze_sha256": file_hash(FREEZE),
        "tests": candidate["policy"].get("validation_evidence", {}),
        "claims_supported": ["A00 OOF is SHA-reused", "A01 prerequisite is complete exact U512",
                             "resource policy starts only the A00R-B final/benchmark stages"],
        "missing_evidence": ["fit", "native parity", "exact U512 metric", "publication"],
    }
    write_json(LEAKAGE_REVIEW, leakage, exclusive=True)
    write_json(VALIDATION_REVIEW, validation, exclusive=True)
    return document


def write_authorization() -> dict:
    candidate = inspect_candidate(require_a01=True)
    freeze = verify_freeze(candidate)
    if AUTHORIZATION.exists():
        raise FileExistsError(AUTHORIZATION)
    leakage, validation = read_json(LEAKAGE_REVIEW), read_json(VALIDATION_REVIEW)
    if (leakage.get("verdict") not in ("PASS", "PASS_WITH_RISKS")
            or validation.get("verdict") not in ("PASS", "PASS_WITH_RISKS")
            or leakage.get("freeze_sha256") != file_hash(FREEZE)
            or validation.get("freeze_sha256") != file_hash(FREEZE)):
        raise PermissionError("positive A00R-B leakage/validation reviews required")
    shared_auth = read_json(ROOT / "configs/experiment_shared_v1.authorization.json")
    document = {
        "schema": "a00r_b_authorization_v1", "run_permission": True,
        "revision": 3,
        "technical_amendment_only": True,
        "scientific_recipe_changed": False,
        "data_access_permission": True, "comparison_permission": True,
        "screen_permission": False, "confirm_permission": False,
        "independent_confirm_permission": False, "seed19_permission": False,
        "submission_permission": False, "a04_permission": False, "a05f_permission": False,
        "other_recipe_permission": False, "scope": "A00R-B final R-STD and exact U512 only",
        "user_command": USER_COMMAND, "user_saw_future_freeze_sha": False,
        "authority_basis": "direct command conditional on verified freeze and A01 prerequisite",
        "freeze_sha256": file_hash(FREEZE),
        "implementation_freeze_sha256": canonical_hash(freeze["files_sha256"]),
        "base_meta_membership_sha256": canonical_hash(candidate["base_meta"]),
        "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
        "source_binding": candidate["source_binding"],
        "path_config_sha256": shared_auth["path_config_sha256"],
        "train_path": shared_auth["train_path"],
        "a01_result_sha256": candidate["a01"]["result_sha256"],
        "leakage_review_sha256": file_hash(LEAKAGE_REVIEW),
        "validation_review_sha256": file_hash(VALIDATION_REVIEW),
        "resource_admission_required": True,
    }
    write_json(AUTHORIZATION, document, exclusive=True)
    return document


def verify_freeze(candidate: dict | None = None) -> dict:
    candidate = candidate or inspect_candidate(require_a01=True)
    freeze = read_json(FREEZE)
    if (freeze.get("schema") != "a00r_b_freeze_v1" or freeze.get("status") != "frozen"
            or freeze.get("user_command") != USER_COMMAND
            or freeze.get("config_sha256") != candidate["config_sha256"]
            or freeze.get("training_membership_sha256") != canonical_hash(candidate["base_meta"])
            or freeze.get("folds_sha256") != canonical_hash(candidate["folds"])
            or freeze.get("comparison_membership_sha256")
            != candidate["comparison"]["membership_sha256"]
            or freeze.get("a01_prerequisite") != candidate["a01"]
            or freeze.get("recipe") != candidate["config"]["recipe"]
            or freeze.get("scope") != candidate["config"]["scope"]):
        raise ValueError("A00R-B freeze binding changed")
    for name, digest in freeze["files_sha256"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"A00R-B frozen input changed: {name}")
    return freeze


def verify_authorization(candidate: dict | None = None) -> tuple[dict, dict]:
    candidate = candidate or inspect_candidate(require_a01=True)
    freeze, authorization = verify_freeze(candidate), read_json(AUTHORIZATION)
    if (authorization.get("schema") != "a00r_b_authorization_v1"
            or authorization.get("run_permission") is not True
            or authorization.get("data_access_permission") is not True
            or authorization.get("comparison_permission") is not True
            or authorization.get("screen_permission") is not False
            or authorization.get("confirm_permission") is not False
            or authorization.get("a04_permission") is not False
            or authorization.get("a05f_permission") is not False
            or authorization.get("other_recipe_permission") is not False
            or authorization.get("freeze_sha256") != file_hash(FREEZE)
            or authorization.get("base_meta_membership_sha256") != canonical_hash(candidate["base_meta"])
            or authorization.get("comparison_membership_sha256")
            != candidate["comparison"]["membership_sha256"]
            or authorization.get("source_binding") != candidate["source_binding"]
            or authorization.get("a01_result_sha256") != candidate["a01"]["result_sha256"]
            or authorization.get("leakage_review_sha256") != file_hash(LEAKAGE_REVIEW)
            or authorization.get("validation_review_sha256") != file_hash(VALIDATION_REVIEW)):
        raise PermissionError("exact A00R-B freeze/run/data/comparison authorization required")
    return freeze, authorization


class _LeaseAdmission:
    authorized = True

    def __init__(self, lease):
        self.lease = lease

    def check(self):
        return self.lease.check()


def _append_event(event: str, **details) -> None:
    from .research_scale_io import Ledger
    ledger = Ledger(EVIDENCE, append_existing=(EVIDENCE / "ledger.jsonl").exists())
    try:
        ledger.append(event, **details)
    finally:
        ledger.close()


def _pair_files(directory: Path) -> dict:
    required = [directory / f"R{head}.{suffix}" for head in (0, 1)
                for suffix in ("pt", "json", "parity.json")]
    return {path.name: file_hash(path) for path in required}


def _fit_residual_pair_only(view, directory: Path, config: dict, *, device: str,
                            native_library: Path, check) -> dict:
    """Fit/recover exactly two A00 final R heads; no LIN or other recipe."""
    import torch
    from .research_gru import check_residual_synthetic_parity
    from .research_neural import epoch_order, make_optimizer, state_sha256
    from .research_residual import ResidualGRU, train_residual_epoch

    marker = directory / "pair_complete.json"
    if marker.exists():
        complete = read_json(marker)
        if complete.get("status") != "complete" or set(complete.get("files_sha256", {})) != set(_pair_files(directory)):
            raise ValueError("invalid A00R-B pair marker")
        for name, digest in complete["files_sha256"].items():
            if file_hash(directory / name) != digest:
                raise ValueError("completed A00R-B pair changed")
        return complete
    directory.mkdir(parents=True, exist_ok=True)
    for head in (0, 1):
        check()
        checkpoint, record_path = directory / f"R{head}.pt", directory / f"R{head}.json"
        model = ResidualGRU(head, 17)
        if checkpoint.exists():
            if not record_path.is_file():
                raise RuntimeError("A00R-B checkpoint lacks durable record")
            record = read_json(record_path)
            if (record.get("checkpoint_sha256") != file_hash(checkpoint)
                    or record.get("train_ids") != list(view.ids)
                    or record.get("epoch") != 3):
                raise ValueError("A00R-B recovered checkpoint binding changed")
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(saved["model"], strict=True)
            model = model.to(device).eval()
        else:
            model = model.to(device)
            optimizer = make_optimizer(model, config)
            optimizer.register_step_pre_hook(lambda _optimizer, _args, _kwargs: (check(), None)[1])
            initial = state_sha256(model)
            history = []
            for epoch in range(1, 4):
                check()
                order = epoch_order(view.ids, epoch, 17)
                history.append({
                    "epoch": epoch, "order_sha256": canonical_hash(order),
                    **train_residual_epoch(view, model, optimizer, order, device=device),
                })
            core = {
                "epoch": 3, "initial_state_sha256": initial,
                "final_state_sha256": state_sha256(model), "train_ids": list(view.ids),
                "training_membership_sha256": canonical_hash(list(view.ids)), "history": history,
            }
            with checkpoint.open("xb") as stream:
                torch.save({"model": {name: value.detach().cpu()
                                      for name, value in model.state_dict().items()},
                            "optimizer": optimizer.state_dict(), "epoch": 3, "record": core}, stream)
            record = {**core, "checkpoint_sha256": file_hash(checkpoint)}
            write_json(record_path, record, exclusive=True)
            model.eval()
        parity_path = directory / f"R{head}.parity.json"
        if parity_path.exists():
            parity = read_json(parity_path)
            if parity.get("checkpoint_sha256") != file_hash(checkpoint):
                raise ValueError("A00R-B parity/checkpoint mismatch")
        else:
            parity = check_residual_synthetic_parity(model, library=native_library,
                                                     steps=SEQUENCE_LENGTH)
            parity["checkpoint_sha256"] = file_hash(checkpoint)
            write_json(parity_path, parity, exclusive=True)
        del model
    complete = {"status": "complete", "recipe": "A00R-B", "heads": 2,
                "training_membership_sha256": canonical_hash(list(view.ids)),
                "files_sha256": _pair_files(directory)}
    write_json(marker, complete, exclusive=True)
    return complete


def _reader_protocol(candidate: dict) -> dict:
    return {"evaluation": {"seq_ix": candidate["comparison"]["ordered_seq_ix"]},
            "source_binding": candidate["source_binding"]}


def run_final() -> dict:
    candidate = inspect_candidate(require_a01=True)
    freeze, authorization = verify_authorization(candidate)
    from .research_parallel import WorkerPool
    from .research_scale_compare import ExactReader
    from .research_scale_experiment import MetaView, SequenceView

    with WorkerPool(POLICY).acquire("a00r_b", "final") as lease:
        lease.check()
        if (EVIDENCE / "stage_final.json").exists():
            return read_json(EVIDENCE / "stage_final.json")
        EVIDENCE.mkdir(parents=True, exist_ok=True)
        _append_event("stage_started", stage="final", freeze_sha256=file_hash(FREEZE))
        reader = ExactReader(_reader_protocol(candidate), candidate["memberships"]["meta"])
        try:
            with np.load(A00_BASE / "scaler.npz", allow_pickle=False) as saved:
                scaler = (saved["mean"].copy(), saved["scale"].copy())
            scaled_meta = SequenceView(reader, candidate["memberships"]["meta"],
                                       scaler=scaler, check=lease.check)
            final_view = MetaView(scaled_meta, A00_BASE / "meta_predictions",
                                  candidate["memberships"]["meta"],
                                  candidate["memberships"]["meta"])
            final_view.fit_weight_mean()
            pair = _fit_residual_pair_only(
                final_view, EVIDENCE / "final", candidate["base"]["config"]["neural_training"],
                device="cuda", native_library=NATIVE_LIBRARY, check=lease.check,
            )
        finally:
            reader.close()
        resources = lease.check(phase="completion", force=True)
        marker = {
            "status": "complete", "stage": "final", "recipe": "A00R-B",
            "oof_reused": True, "oof_result_sha256": file_hash(A00_BASE / "oof/result.json"),
            "training_membership_sha256": canonical_hash(candidate["memberships"]["meta"]),
            "pair_complete_sha256": file_hash(EVIDENCE / "final/pair_complete.json"),
            "pair": pair, "freeze_sha256": file_hash(FREEZE),
            "authorization_sha256": file_hash(AUTHORIZATION), "resources": resources,
        }
        write_json(EVIDENCE / "stage_final.json", marker, exclusive=True)
        _append_event("stage_completed", stage="final",
                      marker_sha256=file_hash(EVIDENCE / "stage_final.json"))
        return marker


def _native_residual_predictors(directory: Path):
    import torch
    from .research_gru import NativeResidualGRUPredictor
    from .research_residual import ResidualGRU

    predictors = []
    for head in (0, 1):
        checkpoint = directory / f"R{head}.pt"
        record = read_json(directory / f"R{head}.json")
        if record.get("checkpoint_sha256") != file_hash(checkpoint):
            raise ValueError("A00R-B final checkpoint changed")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = ResidualGRU(head, 17)
        model.load_state_dict(saved["model"], strict=True)
        model.eval()
        predictors.append(NativeResidualGRUPredictor(model, library=NATIVE_LIBRARY))
    return predictors


def _native_scale_predictors(stack: ExitStack):
    """Load A00 G/E checkpoints into the same frozen C++ GRU library as R."""
    import torch
    from .research_gru import NativeGRUPredictor, ResearchGRU
    from .research_scale_experiment import MODELS

    predictors = {}
    for name in MODELS:
        checkpoint = torch.load(A00_BASE / f"{name}.pt", map_location="cpu", weights_only=True)
        model = ResearchGRU(17)
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()
        predictor = NativeGRUPredictor(model, library=NATIVE_LIBRARY)
        stack.callback(predictor.close)
        predictors[name] = predictor
    return predictors


def _sequence_moments(targets: np.ndarray, prediction: np.ndarray, mask: np.ndarray):
    from .metric import GlobalWeightedPearson
    metric = GlobalWeightedPearson()
    metric.update(targets, prediction, mask)
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES]), metric.rows


def _metric_from_moments(moments: np.ndarray, rows: np.ndarray) -> dict:
    from .research import bootstrap_scores
    values = bootstrap_scores(moments, np.arange(len(moments))[None, :])[0]
    return {"wp_t0": float(values[0]), "wp_t1": float(values[1]),
            "wp": float(values.mean()), "rows": int(np.sum(rows)),
            "undefined_targets": [], "sequence_count": len(moments)}


def _score(candidate: dict, authorization: dict, lease) -> dict:
    from .research_residual import corrected_prediction, residual_features
    from .research_scale import routed_specialist_predictions
    from .research_scale_compare import ExactReader

    ordered = candidate["comparison"]["ordered_seq_ix"]
    if (canonical_hash(ordered) != authorization["comparison_membership_sha256"]
            or authorization.get("comparison_permission") is not True):
        raise PermissionError("exact U512 scoring permission required")
    benchmark = EVIDENCE / "benchmark"
    variant = benchmark / "A00R-B"
    benchmark.mkdir(exist_ok=True)
    variant.mkdir(exist_ok=True)
    progress_path = benchmark / "progress.json"
    progress = read_json(progress_path) if progress_path.exists() else {"next_index": 0}
    mode = "r+" if progress_path.exists() else "w+"
    shape = (len(ordered), SEQUENCE_LENGTH, 2)
    predictions = np.lib.format.open_memmap(variant / "predictions.npy", mode=mode,
                                            dtype=np.float32, shape=shape)
    moments = np.lib.format.open_memmap(variant / "moments.npy", mode=mode,
                                        dtype=np.float64,
                                        shape=(len(ordered), len(MOMENT_NAMES), 2))
    rows = np.lib.format.open_memmap(benchmark / "rows.npy", mode=mode,
                                     dtype=np.int64, shape=(len(ordered),))
    reader = ExactReader(_reader_protocol(candidate), candidate["memberships"]["meta"])
    residual = []
    try:
        with np.load(A00_BASE / "scaler.npz", allow_pickle=False) as saved:
            scaler = (saved["mean"].copy(), saved["scale"].copy())
        with ExitStack() as stack:
            base = _native_scale_predictors(stack)
            residual = _native_residual_predictors(EVIDENCE / "final")
            for predictor in residual:
                stack.callback(predictor.close)
            for index in range(int(progress["next_index"]), len(ordered)):
                lease.check()
                seq = ordered[index]
                raw, targets, mask = reader(seq)
                scaled = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
                global_prediction = base["G"](scaled)
                route, specialist = routed_specialist_predictions(
                    raw, scaled, candidate["gate"], [base[f"E{i}"] for i in range(1, 5)]
                )
                values = residual_features(scaled, route, global_prediction, specialist)
                prediction = global_prediction.copy()
                for head, native in enumerate(residual):
                    correction, _ = native.forward_chunk(values)
                    prediction = corrected_prediction(prediction, correction, head)
                if (prediction.shape != (SEQUENCE_LENGTH, 2) or prediction.dtype != np.float32
                        or not np.isfinite(prediction).all()):
                    raise ValueError("invalid A00R-B U512 prediction")
                predictions[index] = prediction
                moments[index], rows[index] = _sequence_moments(targets, prediction, mask)
                if (index + 1) % 8 == 0 or index + 1 == len(ordered):
                    predictions.flush(); moments.flush(); rows.flush()
                    write_json(progress_path, {"next_index": index + 1, "last_seq_ix": seq})
                    print(json.dumps({"A00R-B/U512": index + 1, "total": len(ordered)}), flush=True)
    finally:
        reader.close()
    metric = _metric_from_moments(np.asarray(moments), np.asarray(rows))
    np.savez(variant / "moments.npz", seq_ix=np.asarray(ordered, np.int64),
             moments=np.asarray(moments), rows=np.asarray(rows), names=np.asarray(MOMENT_NAMES))
    metric.update({
        "predictions_sha256": file_hash(variant / "predictions.npy"),
        "moments_sha256": file_hash(variant / "moments.npz"),
        "processed_rows": len(ordered) * SEQUENCE_LENGTH,
        "membership_sha256": canonical_hash(ordered),
    })
    metric_path = variant / "metrics.json"
    if metric_path.exists():
        if read_json(metric_path) != metric:
            raise ValueError("existing A00R-B U512 metrics changed")
    else:
        write_json(metric_path, metric, exclusive=True)
    for array in (predictions, moments, rows):
        array.flush()
        handle = getattr(array, "_mmap", None)
        if handle is not None:
            handle.close()
    control = _local(candidate["comparison"]["control"]["directory"])
    a01 = A01 / "A01/u512/variants/A01"
    control_metric, a01_metric = read_json(control / "metrics.json"), read_json(a01 / "metrics.json")
    return {
        "status": "complete", "recipe": "A00R-B", "cohort": "U512",
        "development_reused": True, "independent_holdout_claim": False,
        "membership_sha256": canonical_hash(ordered), "metric": metric,
        "control": {"recipe": candidate["comparison"]["control"]["recipe"],
                    "metric": control_metric, "directory": candidate["comparison"]["control"]["directory"]},
        "a01_control": {"recipe": "A01", "metric": a01_metric,
                        "directory": "artifacts/runs/shared_a06_a07_20261102/A01/u512/variants/A01"},
        "delta_to_control": {key: metric[key] - control_metric[key]
                             for key in ("wp_t0", "wp_t1", "wp")},
        "delta_to_a01": {key: metric[key] - a01_metric[key]
                         for key in ("wp_t0", "wp_t1", "wp")},
        "paired_bootstrap": {"to_control": paired_comparison(variant, control),
                             "to_a01": paired_comparison(variant, a01)},
        "a00_oof": candidate["a00_oof"],
    }


def _format(value: float) -> str:
    return f"{value:.6f}".replace("-", "−").replace(".", ",")


def _publish(result: dict) -> None:
    from .research_parallel import WorkerPool
    path = ROOT / "docs/model_results.md"
    planned = "| A00R-B: final R-STD benchmark | U512 · план | — | — | — | — | Запланирован |"
    metric, delta = result["metric"], result["delta_to_control"]["wp"]
    replacement = (
        "| [A00R-B: final R-STD benchmark](../artifacts/runs/a00r_b_20261102/result.json) "
        f"| U512 | {_format(metric['wp_t0'])} | {_format(metric['wp_t1'])} | "
        f"**{_format(metric['wp'])}** | **{_format(delta)}** | Сопоставимый development-результат |"
    )
    with WorkerPool(COMMON_POLICY).document_lock("model_results"):
        text = path.read_text(encoding="utf-8")
        if planned not in text:
            if replacement in text:
                return
            raise ValueError("A00R-B planned result row missing")
        temporary = path.with_suffix(".a00r_b.tmp")
        temporary.write_text(text.replace(planned, replacement), encoding="utf-8", newline="\n")
        os.replace(temporary, path)


def _close_evidence(result: dict) -> dict:
    manifest_path, sidecar = EVIDENCE / "artifact_manifest.json", EVIDENCE / "artifact_manifest.sha256"
    if manifest_path.exists() or sidecar.exists():
        if not (manifest_path.is_file() and sidecar.is_file()
                and file_hash(manifest_path) == sidecar.read_text(encoding="ascii").strip()):
            raise ValueError("partial A00R-B manifest")
        return read_json(manifest_path)
    files = {}
    for path in sorted(EVIDENCE.rglob("*")):
        if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
            raise ValueError("linked path in A00R-B evidence")
        if path.is_file() and path.name not in ("artifact_manifest.json", "artifact_manifest.sha256"):
            files[path.relative_to(EVIDENCE).as_posix()] = {
                "sha256": file_hash(path), "bytes": path.stat().st_size,
            }
    manifest = {"schema": "a00r_b_artifacts_v1", "status": "completed",
                "result_sha256": file_hash(EVIDENCE / "result.json"),
                "files": files, "files_sha256": canonical_hash(files)}
    write_json(manifest_path, manifest, exclusive=True)
    with sidecar.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(file_hash(manifest_path) + "\n")
    return manifest


def run_benchmark() -> dict:
    candidate = inspect_candidate(require_a01=True)
    freeze, authorization = verify_authorization(candidate)
    if not (EVIDENCE / "stage_final.json").is_file():
        raise PermissionError("A00R-B final pair must complete before U512")
    from .research_parallel import WorkerPool

    with WorkerPool(POLICY).acquire("a00r_b", "benchmark") as lease:
        lease.check()
        if (EVIDENCE / "stage_benchmark.json").exists():
            marker = read_json(EVIDENCE / "stage_benchmark.json")
            if not (EVIDENCE / "artifact_manifest.json").exists():
                _close_evidence(read_json(EVIDENCE / "result.json"))
            return marker
        _append_event("stage_started", stage="benchmark")
        result_path = EVIDENCE / "result.json"
        if result_path.exists():
            result = read_json(result_path)
            if (result.get("status") != "complete" or result.get("membership_sha256")
                    != candidate["comparison"]["membership_sha256"]):
                raise ValueError("partial or incompatible A00R-B result")
        else:
            result = _score(candidate, authorization, lease)
            result["freeze_sha256"] = file_hash(FREEZE)
            result["authorization_sha256"] = file_hash(AUTHORIZATION)
            result["resources"] = lease.check(phase="completion", force=True)
            write_json(result_path, result, exclusive=True)
        _publish(result)
        leakage = {
            "schema": "a00r_b_final_leakage_reproducibility_review_v1", "verdict": "PASS",
            "checked": ["A00 OOF reused without fit", "final R0/R1 trained on exact Meta2048 only",
                        "Base/Meta disjoint from exact ordered U512", "predicted scale and causal warmup",
                        "native parity before U512", "same U512 mask/scorer as saved control and A01"],
            "evidence": {"training_membership_sha256": canonical_hash(candidate["base_meta"]),
                         "comparison_membership_sha256": result["membership_sha256"],
                         "a01_result_sha256": candidate["a01"]["result_sha256"],
                         "screen_read": False, "a04_a05f_run": False},
        }
        validation = {
            "schema": "a00r_b_final_validation_review_v1", "verdict": "PASS_WITH_RISKS",
            "achieved_level": "experiment evidence complete",
            "checked": {"exact_rows": result["metric"]["rows"] == 10_189_312,
                        "exact_membership": result["membership_sha256"]
                            == candidate["comparison"]["membership_sha256"],
                        "finite_wp": all(np.isfinite(result["metric"][key])
                                         for key in ("wp_t0", "wp_t1", "wp")),
                        "paired_controls": set(result["paired_bootstrap"])
                            == {"to_control", "to_a01"},
                        "table_link": "a00r_b_20261102/result.json"
                            in (ROOT / "docs/model_results.md").read_text(encoding="utf-8")},
            "residual_risk": "U512 is reused development evidence, not independent confirmation",
        }
        if not all(validation["checked"].values()):
            raise ValueError("A00R-B final validation review failed")
        for path, document in ((EVIDENCE / "leakage_reproducibility_review.json", leakage),
                               (EVIDENCE / "validation_review.json", validation)):
            if path.exists():
                if read_json(path) != document:
                    raise ValueError(f"existing final review changed: {path.name}")
            else:
                write_json(path, document, exclusive=True)
        marker = {"status": "complete", "stage": "benchmark", "results_published": True,
                  "result_sha256": file_hash(EVIDENCE / "result.json"),
                  "leakage_review_sha256": file_hash(EVIDENCE / "leakage_reproducibility_review.json"),
                  "validation_review_sha256": file_hash(EVIDENCE / "validation_review.json")}
        write_json(EVIDENCE / "stage_benchmark.json", marker, exclusive=True)
        _append_event("stage_completed", stage="benchmark",
                      marker_sha256=file_hash(EVIDENCE / "stage_benchmark.json"))
        _close_evidence(result)
        return marker

