"""A09/A09S X1 GRU specialists with fail-closed scientific bindings.

This module owns only the X1-specific model, masks, views and preparation
contract.  It reuses the common neural/residual/scorer primitives and never
opens data at import time.  Real fit remains gated by an immutable freeze,
independent reviews, the shared worker pool and the single native C++ GRU core.
"""

from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import os
import copy
from pathlib import Path
import tomllib
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from .data import SEQUENCE_LENGTH, WARMUP_STEPS
from .research import PopulationMoments, canonical_hash, expanded_features, file_hash, write_json


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiment_x1_specialists_v1.toml"
FREEZE = ROOT / "configs/experiment_x1_specialists_v1.freeze.json"
LEAKAGE_REVIEW = ROOT / "configs/experiment_x1_specialists_v1.leakage_review.json"
VALIDATION_REVIEW = ROOT / "configs/experiment_x1_specialists_v1.validation_review.json"
AUTHORIZATION = ROOT / "configs/experiment_x1_specialists_v1.authorization.json"
EVIDENCE = ROOT / "artifacts/runs/x1_a09_a09s_20261103"
INPUT_SIZE = 448
HIDDEN_SIZE = 64
NUM_LAYERS = 2
OUTPUT_SIZE = 2
MODEL_NAMES = ("G", "E1", "E2", "E3", "E4")
RECIPES = ("A09", "A09S")
BENCHMARK_VARIANTS = {
    recipe: (recipe, f"{recipe}-LIN", f"{recipe}-NOE", f"{recipe}-NOE-LIN")
    for recipe in RECIPES
}
S4_NAMESPACE = "5plus2-followup/s4"
S4_SEED = 17
ACTIVE_POLICY_BEFORE_A08_A09_SHA256 = "2dc2f18f096855f4ad6a6f801eac1bd5c77e336a02b46486cbeca010cb91e051"
PENDING_POLICY_SHA256 = "d18cff3e68268f767c00b0571024d9c03e9189b38e87dcd4aa31d1ad41cb2ac4"


def _read_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _replace_json(path: Path | str, value: Mapping) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    write_json(temporary, dict(value))
    os.replace(temporary, path)


def _local(path: str | Path) -> Path:
    value = (ROOT / Path(path)).resolve()
    try:
        value.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError("path escapes repository") from exc
    return value


def load_config(path: Path | str = CONFIG) -> dict:
    with Path(path).open("rb") as stream:
        return tomllib.load(stream)


def s4_phase(seq_ix: int, *, seed: int = S4_SEED) -> int:
    """Return the frozen per-sequence S4 phase without using seq_ix as a feature."""
    if type(seq_ix) is not int or seq_ix < 0 or seed != S4_SEED:
        raise ValueError("S4 requires a nonnegative integer seq_ix and frozen seed17")
    payload = f"{S4_NAMESPACE}\n{seed}\n{seq_ix}\n".encode("ascii")
    return hashlib.sha256(payload).digest()[0] % 4


def s4_loss_mask(seq_ix: int, need_prediction: np.ndarray) -> np.ndarray:
    """Exact A09S supervised rows; state still advances on the returned false rows."""
    mask = np.asarray(need_prediction)
    if mask.shape != (SEQUENCE_LENGTH,) or mask.dtype != np.bool_:
        raise ValueError("need_prediction must be bool[20000]")
    expected = np.arange(SEQUENCE_LENGTH) >= WARMUP_STEPS
    if not np.array_equal(mask, expected):
        raise ValueError("need_prediction differs from the frozen training mask")
    steps = np.arange(SEQUENCE_LENGTH, dtype=np.int64)
    selected = mask & (((steps - WARMUP_STEPS) % 4) == s4_phase(seq_ix))
    expected_rows = 4976 if s4_phase(seq_ix) == 0 else 4975
    if selected[:WARMUP_STEPS].any() or int(selected.sum()) != expected_rows:
        raise RuntimeError("invalid S4 coverage")
    return selected


class X1GRU(nn.Module):
    """Exact GRU(448,64,2)+Linear(64,2) training model for A09/A09S."""

    context_steps = 0
    input_size = INPUT_SIZE
    representation = "X1"

    def __init__(self, seed: int = 17):
        super().__init__()
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        with torch.random.fork_rng(devices=[]):
            self.gru = nn.GRU(
                INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, batch_first=True,
                bias=True, dropout=0.0, bidirectional=False,
                device="cpu", dtype=torch.float32,
            )
            self.head = nn.Linear(
                HIDDEN_SIZE, OUTPUT_SIZE, bias=True, device="cpu", dtype=torch.float32,
            )
        generator = torch.Generator(device="cpu").manual_seed(seed)
        bound = HIDDEN_SIZE ** -0.5
        with torch.no_grad():
            for layer in range(NUM_LAYERS):
                for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                    getattr(self.gru, f"{name}_l{layer}").uniform_(
                        -bound, bound, generator=generator,
                    )
            nn.init.xavier_uniform_(self.head.weight, gain=1.0, generator=generator)
            self.head.bias.zero_()

    def initial_state(self, batch: int, device=None) -> torch.Tensor:
        if batch <= 0:
            raise ValueError("batch must be positive")
        return torch.zeros(
            NUM_LAYERS, batch, HIDDEN_SIZE, dtype=torch.float32,
            device=device if device is not None else self.head.weight.device,
        )

    def forward_chunk(self, x: torch.Tensor, state=None):
        if x.ndim != 3 or x.shape[2] != INPUT_SIZE or x.dtype != torch.float32:
            raise ValueError("x must be float32 [batch,steps,448]")
        if state is None:
            state = self.initial_state(x.shape[0], x.device)
        if state.shape != (NUM_LAYERS, x.shape[0], HIDDEN_SIZE):
            raise ValueError("state must have shape [2,batch,64]")
        if not x.shape[1]:
            return x.new_empty((x.shape[0], 0, OUTPUT_SIZE)), state
        output, state = self.gru(x, state)
        return self.head(output), state

    def forward(self, x: torch.Tensor, state=None):
        return self.forward_chunk(x, state)


def fit_x1_scaler(reader, ordered_base_ids: Sequence[int], *, check=lambda: None):
    """Fit one all-row Base-only scaler and both recipe-specific weight means."""
    ids = [int(value) for value in ordered_base_ids]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Base membership must be nonempty and unique")
    moments = PopulationMoments(INPUT_SIZE)
    weight_sums = {"A09": np.zeros(2, np.float64), "A09S": np.zeros(2, np.float64)}
    scored = {"A09": 0, "A09S": 0}
    for seq_ix in ids:
        check()
        raw, targets, mask = reader(seq_ix)
        values = expanded_features(raw, "X1")
        if values.shape != (SEQUENCE_LENGTH, INPUT_SIZE) or values.dtype != np.float32:
            raise ValueError("invalid X1 feature sequence")
        moments.update(values)
        for recipe, selected in (("A09", mask), ("A09S", s4_loss_mask(seq_ix, mask))):
            clipped = np.clip(targets[selected], -2.0, 2.0).astype(np.float32, copy=False)
            weight_sums[recipe] += np.abs(clipped).astype(np.float64).sum(axis=0)
            scored[recipe] += int(selected.sum())
    mean, scale = moments.scaler()
    weights = {
        recipe: (weight_sums[recipe] / scored[recipe]).astype(np.float32)
        for recipe in RECIPES
    }
    if (mean.shape != (INPUT_SIZE,) or scale.shape != (INPUT_SIZE,)
            or any(value.shape != (2,) or np.any(value <= 0) or not np.isfinite(value).all()
                   for value in weights.values())):
        raise ValueError("invalid Base scaler or target weight means")
    return (mean, scale), weights, scored


class X1SequenceView:
    """Capability-restricted all-row X1 transform for one frozen membership."""

    def __init__(self, reader, ids: Sequence[int], scaler, weight_mean,
                 *, recipe: str, supervised: bool, check=lambda: None):
        if recipe not in RECIPES:
            raise ValueError("unknown X1 recipe")
        self.reader = reader
        self.ids = [int(value) for value in ids]
        if not self.ids or len(self.ids) != len(set(self.ids)):
            raise ValueError("view membership must be nonempty and unique")
        self.allowed = set(self.ids)
        self.mean = np.asarray(scaler[0])
        self.scale = np.asarray(scaler[1])
        self.weight_mean = np.asarray(weight_mean)
        if (self.mean.shape != (INPUT_SIZE,) or self.scale.shape != (INPUT_SIZE,)
                or self.mean.dtype != np.float32 or self.scale.dtype != np.float32
                or np.any(self.scale <= 0) or not np.isfinite(self.mean).all()
                or not np.isfinite(self.scale).all() or self.weight_mean.shape != (2,)
                or self.weight_mean.dtype != np.float32 or np.any(self.weight_mean <= 0)):
            raise ValueError("invalid frozen X1 scaler/weights")
        self.recipe = recipe
        self.supervised = bool(supervised)
        self.check = check

    def get(self, seq_ix: int, representation: str = "X1"):
        if representation != "X1":
            raise ValueError("X1 view cannot serve another representation")
        if type(seq_ix) is not int or seq_ix not in self.allowed:
            raise PermissionError("sequence outside this X1 view")
        self.check()
        raw, targets, mask = self.reader(seq_ix)
        values = expanded_features(raw, "X1")
        values = np.asarray((values - self.mean) / self.scale, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite scaled X1")
        selected = s4_loss_mask(seq_ix, mask) if self.supervised and self.recipe == "A09S" else mask
        return values, targets, selected


def base_training_ids(base: Sequence[int], labels: Mapping[str, int], model_name: str) -> list[int]:
    if model_name not in MODEL_NAMES:
        raise ValueError("unknown base model")
    ids = [int(value) for value in base]
    if model_name == "G":
        return ids
    route = MODEL_NAMES.index(model_name) - 1
    selected = [seq for seq in ids if labels.get(str(seq)) == route]
    if not selected:
        raise ValueError("empty specialist membership")
    return selected


def _validate_neural_contract(config: dict) -> None:
    neural = config["neural"]
    expected = {
        "dtype": "float32", "initialization_device": "cpu", "seed": 17,
        "epochs": 3, "checkpoint": "fixed final epoch3", "batch_sequences": 8,
        "chunk_steps": 256, "tbptt_detach": True, "gradient_accumulation": 1,
        "optimizer": "AdamW", "learning_rate": 0.001, "betas": [0.9, 0.999],
        "epsilon": 1e-8, "weight_decay_ndim_ge_2": 0.0001,
        "weight_decay_bias": 0.0, "amsgrad": False, "foreach": False,
        "fused": False, "scheduler": "none", "gradient_norm_clip": 1.0,
        "gradient_norm_type": 2.0, "dropout": 0.0, "amp": False,
        "tf32": False, "deterministic_algorithms": True,
        "cudnn_benchmark": False, "intraop_threads": 4, "interop_threads": 4,
        "epoch_order": "research_neural.epoch_order",
    }
    if neural != expected:
        raise ValueError("neural profile differs from frozen N")


def inspect_candidate(config_path: Path | str = CONFIG) -> dict:
    """Static split/recipe/comparison inspection; never resolves the train path."""
    config_path = Path(config_path)
    config = load_config(config_path)
    _validate_neural_contract(config)
    if (config["experiment"]["recipes"] != list(RECIPES)
            or config["features"]["input_size"] != INPUT_SIZE
            or config["features"]["ordered_blocks"] != ["raw112", "diff112", "EMA16", "EMA128"]
            or config["s4"]["sampling_seed"] != S4_SEED
            or config["scope"]["a11_a12_permission"] is not False
            or config["scope"]["screen_permission"] is not False
            or config["scope"]["negative_meta_does_not_skip_final_or_benchmark"] is not True):
        raise ValueError("A09/A09S scientific scope changed")
    sources = config["sources"]
    split_path, folds_path = _local(sources["split"]), _local(sources["folds"])
    labels_path, comparison_path = _local(sources["labels"]), _local(sources["comparison"])
    split, folded, label_doc, comparison = map(
        _read_json, (split_path, folds_path, labels_path, comparison_path),
    )
    memberships = split["memberships"]
    folds = [folded["folds"][str(index)] for index in range(4)]
    labels = label_doc["labels"]
    from .research_scale_experiment import validate_memberships
    validate_memberships(memberships, folds, labels)
    if (split["membership_sha256"] != sources["membership_sha256"]
            or folded["split_membership_sha256"] != sources["membership_sha256"]
            or canonical_hash(folds) != sources["folds_sha256"]
            or comparison["membership_sha256"] != sources["comparison_membership_sha256"]
            or len(memberships["base"]) != 6144 or len(memberships["meta"]) != 2048
            or any(len(fold) != 512 for fold in folds)):
        raise ValueError("split/folds/comparison binding changed")
    ancestors = set(memberships["base"]) | set(memberships["meta"])
    overlap = ancestors.intersection(comparison["ordered_seq_ix"])
    if overlap:
        raise ValueError("A09/A09S training membership overlaps U512")
    if (comparison["sequence_count"] != 512 or comparison["scored_rows"] != 10_189_312
            or comparison["control"]["recipe"] != "LightGBM + GRU17, 50/50"):
        raise ValueError("U512 comparison contract changed")
    control = _local(config["comparison"]["control_directory"])
    control_paths = {
        "metrics.json": config["comparison"]["control_metrics_sha256"],
        "moments.npz": config["comparison"]["control_moments_sha256"],
        "predictions.npy": config["comparison"]["control_predictions_sha256"],
        "provenance.json": config["comparison"]["control_provenance_sha256"],
    }
    if any(file_hash(control / name) != digest for name, digest in control_paths.items()):
        raise ValueError("exact saved U512 control changed")
    control_metrics = _read_json(control / "metrics.json")
    if (control_metrics.get("membership_sha256") != comparison["membership_sha256"]
            or control_metrics.get("rows") != comparison["scored_rows"]
            or abs(control_metrics.get("wp", 0.0) - config["comparison"]["control_mean"]) > 1e-15):
        raise ValueError("U512 control metrics differ from the frozen binding")
    policy_path = _local(config["resources"]["policy"])
    policy_status = "missing"
    if policy_path.is_file():
        policy = _read_json(policy_path)
        worker = policy.get("workers", {}).get(config["resources"]["worker_id"])
        expected_stages = set(config["resources"]["stages"])
        if (policy.get("execution_enabled") is not True
                or not str(policy.get("validation_status", "")).startswith("passed")
                or not worker or set(worker.get("stages", {})) != expected_stages
                or worker.get("output_directory") != config["experiment"]["evidence_root"]
                or worker.get("cpu_threads") != config["resources"]["cpu_threads"]
                or worker.get("max_ram_bytes") != config["resources"]["max_ram_bytes"]
                or worker.get("max_vram_bytes") != config["resources"]["max_vram_bytes"]
                or worker.get("max_disk_bytes") != config["resources"]["max_disk_bytes"]):
            policy_status = "incompatible"
        else:
            policy_status = "registered"
    pending_policy_path = _local(config["resources"]["pending_policy_review"])
    pending_policy_status = "missing"
    if pending_policy_path.is_file():
        pending = _read_json(pending_policy_path)
        worker = pending.get("workers", {}).get(config["resources"]["worker_id"])
        if (pending.get("execution_enabled") is False
                and pending.get("validation_status") == "pending_a08_a09_admission_validation"
                and worker
                and set(worker.get("stages", {})) == set(config["resources"]["stages"])
                and worker.get("output_directory") == config["experiment"]["evidence_root"]
                and worker.get("cpu_threads") == config["resources"]["cpu_threads"]
                and worker.get("max_ram_bytes") == config["resources"]["max_ram_bytes"]
                and worker.get("max_vram_bytes") == config["resources"]["max_vram_bytes"]
                and worker.get("max_disk_bytes") == config["resources"]["max_disk_bytes"]):
            pending_policy_status = "matching_non_executable_draft"
        else:
            pending_policy_status = "incompatible"
    native_source = _local(config["native"]["single_cpp_core"])
    native_text = native_source.read_text(encoding="utf-8")
    native_status = "x1_abi_declared" if "ac_gru_v2_create" in native_text else "missing_x1_abi"
    paths = (
        split_path, folds_path, labels_path, comparison_path,
        *(control / name for name in control_paths),
        _local(sources["gate_model"]), _local(sources["gate_protocol"]),
        ROOT / "docs/data_contract.md",
        ROOT / "docs/working_plans/scale_specialists_followup_20261102.md",
        ROOT / "scripts/prepare_x1_specialists.py",
        ROOT / "src/alpha_connectome/data.py",
        ROOT / "src/alpha_connectome/features.py",
        ROOT / "src/alpha_connectome/metric.py",
        ROOT / "src/alpha_connectome/research.py",
        ROOT / "src/alpha_connectome/research_neural.py",
        ROOT / "src/alpha_connectome/research_residual.py",
        ROOT / "src/alpha_connectome/research_shared.py",
        ROOT / "src/alpha_connectome/research_parallel.py",
        ROOT / "src/alpha_connectome/research_scale.py",
        ROOT / "src/alpha_connectome/research_scale_experiment.py",
        ROOT / "src/alpha_connectome/research_scale_io.py",
        ROOT / "src/alpha_connectome/research_scale_compare.py",
        ROOT / "src/alpha_connectome/paths.py",
        ROOT / "src/alpha_connectome/research_gru.py",
        Path(__file__), native_source,
    )
    return {
        "config": config,
        "config_path": config_path,
        "config_sha256": file_hash(config_path),
        "memberships": memberships,
        "folds": folds,
        "labels": labels,
        "comparison": comparison,
        "training_u512_overlap": 0,
        "policy_path": policy_path,
        "policy_status": policy_status,
        "pending_policy_path": pending_policy_path,
        "pending_policy_status": pending_policy_status,
        "native_status": native_status,
        "source_sha256": {path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths},
        "data_opened": False,
    }


def activate_common_policy(
    config_path: Path | str = CONFIG,
    *,
    expected_active_sha256: str = ACTIVE_POLICY_BEFORE_A08_A09_SHA256,
    expected_pending_sha256: str = PENDING_POLICY_SHA256,
) -> dict:
    """Atomically activate the reviewed A08/A09 extension on the idle registry."""
    from .research_parallel import (_atomic_json, _digest, _file_lock, _last_record,
                                    WorkerPool)

    config = load_config(config_path)
    active = _local(config["resources"]["policy"])
    pending = _local(config["resources"]["pending_policy_review"])
    if (file_hash(active) != expected_active_sha256
            or file_hash(pending) != expected_pending_sha256):
        raise ValueError("common policy inputs changed before A08/A09 activation")
    draft = _read_json(pending)
    if (draft.get("execution_enabled") is not False
            or draft.get("validation_status") != "pending_a08_a09_admission_validation"):
        raise ValueError("A08/A09 draft is not the reviewed non-executable policy")
    activated = copy.deepcopy(draft)
    activated["execution_enabled"] = True
    activated["validation_status"] = "passed_a08_a09_admission_27_native_repeatability"
    pending_record = activated.pop("pending_activation", None)
    if (not isinstance(pending_record, dict)
            or pending_record.get("active_policy") != "configs/parallel_workers_v1.json"):
        raise ValueError("A08/A09 pending activation contract changed")
    activated["activation"] = {
        "status": "active",
        "explicit_user_approval": "если это нужно для выполнения задачи, то согласовываю",
        "source_pending_policy_sha256": expected_pending_sha256,
        "native_repeatability_fix": "FIX_PROVEN",
        "validation_command": (
            ".venv/Scripts/python.exe -m pytest tests/test_research_x1_specialists.py "
            "tests/test_research_gru.py tests/test_research_h96.py -q "
            "--basetemp .pytest_tmp/x1_runner_native_final"
        ),
        "tests_passed": 27,
        "data_opened": False,
        "scientific_fit_run": False,
        "live_leases_must_be_zero": True,
    }
    # Constructor validation has no registry side effect before acquire().
    temporary = active.with_name(active.name + ".a08_a09.validate.tmp")
    _atomic_json(temporary, activated)
    try:
        WorkerPool(temporary)
    finally:
        temporary.unlink(missing_ok=True)

    directory = ROOT / draft["registry_directory"]
    journal = directory / "accounting.jsonl"
    with _file_lock(directory / "admission.lock", draft["limits"]["lock_timeout_seconds"]):
        if (file_hash(active) != expected_active_sha256
                or file_hash(pending) != expected_pending_sha256):
            raise ValueError("common policy changed while waiting for activation lock")
        record = _last_record(journal)
        checksum = record.pop("sha256")
        if _digest(record) != checksum:
            raise ValueError("resource journal checksum mismatch")
        state = record["state"]
        open_leases = [entry for entry in state.get("leases", {}).values()
                       if not entry.get("closed")]
        if open_leases:
            raise PermissionError("A08/A09 activation requires an idle common registry")
        old_policy_sha = state.get("policy_sha256")
        new_policy_sha = _digest(activated)
        state["events"].append({
            "event": "policy_rebound_append_only",
            "from_policy_sha256": old_policy_sha,
            "to_policy_sha256": new_policy_sha,
            "active_file_before_sha256": expected_active_sha256,
            "pending_policy_sha256": expected_pending_sha256,
            "active_leases": 0,
            "reason": "explicit user-approved A08/A09 research completion",
        })
        state["policy_sha256"] = new_policy_sha
        _atomic_json(active, activated)
        next_record = {
            "sequence": record["sequence"] + 1,
            "previous": checksum,
            "state": state,
        }
        next_checksum = _digest(next_record)
        with journal.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(
                {**next_record, "sha256": next_checksum}, sort_keys=True,
                separators=(",", ":"), ensure_ascii=False, allow_nan=False,
            ) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        state["_journal"] = {
            "sequence": next_record["sequence"], "sha256": next_checksum,
        }
        _atomic_json(directory / "state.json", state)
    pool = WorkerPool(active)
    verified = pool._state()
    return {
        "status": "activated", "policy_sha256": pool.policy_sha256,
        "policy_file_sha256": file_hash(active),
        "journal_sequence": verified["_journal"]["sequence"],
        "journal_head_sha256": verified["_journal"]["sha256"],
        "active_leases": sum(not item["closed"] for item in verified["leases"].values()),
        "workers": list(pool.policy["workers"]),
    }


def freeze_candidate(path: Path | str = FREEZE) -> dict:
    """Create the immutable pre-fit binding only after shared admission/native exist."""
    candidate = inspect_candidate()
    if candidate["policy_status"] != "registered":
        raise PermissionError("x1_a09 is not registered in the shared worker pool")
    if candidate["native_status"] != "x1_abi_declared":
        raise PermissionError("the single native GRU core lacks the X1 ABI")
    value = {
        "schema": "x1_specialists_a09_a09s_freeze_v1",
        "status": "frozen_pending_reviews",
        "config_sha256": candidate["config_sha256"],
        "membership_sha256": candidate["config"]["sources"]["membership_sha256"],
        "folds_sha256": candidate["config"]["sources"]["folds_sha256"],
        "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
        "training_u512_overlap": 0,
        "source_sha256": candidate["source_sha256"],
        "policy_sha256": file_hash(candidate["policy_path"]),
        "recipes": list(RECIPES),
        "recipe_binding": canonical_hash(candidate["config"]),
        "s4_phase_sha256": canonical_hash(
            {str(seq): s4_phase(int(seq)) for seq in candidate["memberships"]["base"]}
        ),
        "run_permission": False,
    }
    path = Path(path)
    if path.exists():
        if _read_json(path) != value:
            raise ValueError("existing X1 freeze differs; create an explicit revision")
    else:
        write_json(path, value, exclusive=True)
    return value


def write_review(path: Path | str, *, kind: str, verdict: str, evidence: Mapping) -> dict:
    if kind not in ("leakage_reproducibility", "validation"):
        raise ValueError("unknown review kind")
    if verdict not in ("PASS", "PASS_WITH_RISKS"):
        raise ValueError("a positive explicit review is required")
    if not isinstance(evidence, Mapping) or not evidence:
        raise ValueError("review evidence must be nonempty")
    value = {"schema": f"x1_specialists_{kind}_review_v1", "verdict": verdict,
             "evidence": dict(evidence)}
    write_json(path, value, exclusive=True)
    return value


def write_authorization(path: Path | str = AUTHORIZATION) -> dict:
    from .paths import DEFAULT_CONFIG, load_data_paths
    from .research_scale_io import source_binding

    candidate = inspect_candidate()
    freeze = _read_json(FREEZE)
    leakage, validation = _read_json(LEAKAGE_REVIEW), _read_json(VALIDATION_REVIEW)
    if (freeze.get("config_sha256") != candidate["config_sha256"]
            or freeze.get("source_sha256") != candidate["source_sha256"]
            or leakage.get("verdict") not in ("PASS", "PASS_WITH_RISKS")
            or validation.get("verdict") not in ("PASS", "PASS_WITH_RISKS")):
        raise PermissionError("freeze or reviews do not authorize A09/A09S")
    value = {
        "schema": "x1_specialists_a09_a09s_authorization_v1",
        "status": "authorized",
        "freeze_sha256": file_hash(FREEZE),
        "leakage_review_sha256": file_hash(LEAKAGE_REVIEW),
        "validation_review_sha256": file_hash(VALIDATION_REVIEW),
        "recipes": list(RECIPES),
        "data_access_permission": True,
        "run_permission": True,
        "comparison_permission": True,
        "u512_scoring_permission": True,
        "screen_permission": False,
        "confirm_permission": False,
        "a11_a12_permission": False,
        "base_meta_membership_sha256": canonical_hash({
            role: candidate["memberships"][role] for role in ("base", "meta")
        }),
        "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
        "source_binding": source_binding(),
        "path_config_sha256": file_hash(DEFAULT_CONFIG),
        "train_path": str(load_data_paths().train),
    }
    write_json(path, value, exclusive=True)
    return value


def checkpoint_payload(model: X1GRU, optimizer, *, recipe: str, model_name: str,
                       epoch: int, history: Sequence[Mapping]) -> dict:
    if recipe not in RECIPES or model_name not in MODEL_NAMES or epoch != 3:
        raise ValueError("checkpoint identity differs from the fixed recipe")
    return {
        "model": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "epoch": 3,
        "recipe": recipe,
        "model_name": model_name,
        "history": list(history),
    }


def completed_files(directory: Path | str, names: Iterable[str]) -> dict:
    """Hash an already durable stage; callers write the marker exclusively."""
    root = Path(directory)
    files = {}
    for name in names:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        files[name] = file_hash(path)
    return files


def _load_completed_base_fit(directory: Path, *, recipe: str, model_name: str,
                             device: str | torch.device = "cpu") -> X1GRU | None:
    marker_path = directory / "complete.json"
    if not marker_path.exists():
        return None
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("recipe") != recipe or marker.get("model_name") != model_name:
        raise ValueError("completed X1 fit identity changed")
    for name, digest in marker.get("files_sha256", {}).items():
        path = directory / name
        if not path.is_file() or file_hash(path) != digest:
            raise ValueError("completed X1 fit artifact changed")
    checkpoint = directory / marker["checkpoint"]
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    if (saved.get("recipe") != recipe or saved.get("model_name") != model_name
            or saved.get("epoch") != 3):
        raise ValueError("completed X1 checkpoint metadata changed")
    model = X1GRU(17).to(device)
    model.load_state_dict(saved["model"], strict=True)
    return model


def _new_attempt(directory: Path) -> Path:
    attempts = directory / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    numbers = []
    for path in attempts.iterdir():
        if path.is_dir() and path.name.startswith("attempt_") and path.name[8:].isdigit():
            numbers.append(int(path.name[8:]))
    result = attempts / f"attempt_{max(numbers, default=0) + 1:02d}"
    result.mkdir()
    return result


def _pending_base_attempt(
    directory: Path, *, recipe: str, model_name: str,
    membership_sha256: str, device: str | torch.device,
) -> tuple[Path, X1GRU, list[Mapping], str] | None:
    """Resume only an epoch-3 checkpoint stopped before parity/record writes."""
    attempts = directory / "attempts"
    if not attempts.exists():
        return None
    candidates = []
    for attempt in sorted(path for path in attempts.iterdir() if path.is_dir()):
        checkpoint = attempt / "epoch_03.pt"
        parity = attempt / "parity.json"
        record = attempt / "record.json"
        if checkpoint.exists() and not parity.exists() and not record.exists():
            candidates.append(attempt)
        elif checkpoint.exists() and (parity.exists() != record.exists()):
            raise ValueError("partial X1 base finalization must be reviewed")
    if not candidates:
        return None
    if len(candidates) != 1:
        raise ValueError("multiple unfinished X1 epoch-3 checkpoints")
    attempt = candidates[0]
    started = json.loads((attempt / "attempt.json").read_text(encoding="utf-8"))
    if (started.get("status") != "started" or started.get("recipe") != recipe
            or started.get("model_name") != model_name
            or started.get("membership_sha256") != membership_sha256):
        raise ValueError("unfinished X1 attempt identity changed")
    checkpoint = attempt / "epoch_03.pt"
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    history = saved.get("history")
    if (saved.get("recipe") != recipe or saved.get("model_name") != model_name
            or saved.get("epoch") != 3 or not isinstance(history, list)
            or [item.get("epoch") for item in history] != [1, 2, 3]
            or any(item.get("sequences") is None for item in history)):
        raise ValueError("unfinished X1 checkpoint metadata changed")
    model = X1GRU(17).to(device)
    model.load_state_dict(saved["model"], strict=True)
    if not all(torch.isfinite(value).all().item() for value in model.state_dict().values()):
        raise FloatingPointError("unfinished X1 checkpoint contains nonfinite weights")
    return attempt, model, history, str(started["initial_state_sha256"])


def fit_or_load_base_model(
    view: X1SequenceView,
    ordered_ids: Sequence[int],
    output_dir: Path | str,
    *,
    recipe: str,
    model_name: str,
    device: str | torch.device,
    native_parity,
    check=lambda: None,
) -> tuple[X1GRU, dict]:
    """Fit one independent G/E checkpoint once; preserve failed attempts.

    ``native_parity`` must exercise the single compiled C++ core on the actual
    final weights.  The durable completion marker is written only after parity.
    """
    if recipe not in RECIPES or model_name not in MODEL_NAMES:
        raise ValueError("invalid A09/A09S base fit identity")
    ids = [int(value) for value in ordered_ids]
    if ids != view.ids or not ids:
        raise ValueError("fit order/view membership mismatch")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    completed = _load_completed_base_fit(
        directory, recipe=recipe, model_name=model_name, device=device,
    )
    if completed is not None:
        marker = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
        return completed, {"status": "reused_complete", **marker}

    from .research_neural import epoch_order, make_optimizer, state_sha256, train_epoch

    membership_sha256 = canonical_hash(ids)
    pending = _pending_base_attempt(
        directory, recipe=recipe, model_name=model_name,
        membership_sha256=membership_sha256, device=device,
    )
    if pending is None:
        attempt = _new_attempt(directory)
        model = X1GRU(17).to(device)
        optimizer = make_optimizer(model)
        def pre_step(_optimizer, _args, _kwargs):
            check()
            return None
        optimizer.register_step_pre_hook(pre_step)
        initial_sha = state_sha256(model)
        write_json(attempt / "attempt.json", {
            "status": "started", "recipe": recipe, "model_name": model_name,
            "membership_sha256": membership_sha256,
            "initial_state_sha256": initial_sha,
        }, exclusive=True)
        history = []
        for epoch in range(1, 4):
            check()
            order = epoch_order(ids, epoch, 17)
            record = train_epoch(
                view, model, optimizer, order, device=device, batch_sequences=8,
                chunk_steps=256, expected_steps=SEQUENCE_LENGTH,
                warmup_steps=WARMUP_STEPS, gradient_norm_clip=1.0,
                gradient_norm_type=2.0, loss_kind="weighted_mse",
                representation="X1",
            )
            history.append({
                "epoch": epoch, "order_sha256": canonical_hash(order), **record,
            })
        checkpoint = attempt / "epoch_03.pt"
        with checkpoint.open("xb") as stream:
            torch.save(checkpoint_payload(
                model, optimizer, recipe=recipe, model_name=model_name,
                epoch=3, history=history,
            ), stream)
    else:
        attempt, model, history, initial_sha = pending
        checkpoint = attempt / "epoch_03.pt"
    check()
    parity = native_parity(model)
    if not isinstance(parity, Mapping) or parity.get("status") not in ("passed", "pass"):
        raise ValueError("native X1 parity did not pass")
    write_json(attempt / "parity.json", dict(parity), exclusive=True)
    record = {
        "recipe": recipe,
        "model_name": model_name,
        "membership_sha256": membership_sha256,
        "initial_state_sha256": initial_sha,
        "final_state_sha256": state_sha256(model),
        "checkpoint_sha256": file_hash(checkpoint),
        "parity_sha256": file_hash(attempt / "parity.json"),
        "history": history,
    }
    write_json(attempt / "record.json", record, exclusive=True)
    relative = attempt.relative_to(directory)
    marker = {
        "status": "complete", "recipe": recipe, "model_name": model_name,
        "checkpoint": (relative / "epoch_03.pt").as_posix(),
        "record": (relative / "record.json").as_posix(),
        "parity": (relative / "parity.json").as_posix(),
    }
    marker["files_sha256"] = completed_files(
        directory, (marker["checkpoint"], marker["record"], marker["parity"]),
    )
    write_json(directory / "complete.json", marker, exclusive=True)
    return model, marker


def persist_shared_x1_scaler(
    output_dir: Path | str,
    scaler,
    weights: Mapping[str, np.ndarray],
    scored_rows: Mapping[str, int],
    *,
    base_membership_sha256: str,
    feature_engine_sha256: str,
) -> dict:
    """Persist the one allowed A09/A09S scaler and exact reuse binding."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    marker_path = directory / "complete.json"
    if marker_path.exists():
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        for name, digest in marker.get("files_sha256", {}).items():
            if file_hash(directory / name) != digest:
                raise ValueError("completed X1 scaler changed")
        return marker
    mean, scale = (np.asarray(value) for value in scaler)
    if (mean.shape != (INPUT_SIZE,) or scale.shape != (INPUT_SIZE,)
            or mean.dtype != np.float32 or scale.dtype != np.float32
            or np.any(scale <= 0) or not np.isfinite(mean).all() or not np.isfinite(scale).all()):
        raise ValueError("invalid X1 scaler")
    if set(weights) != set(RECIPES) or set(scored_rows) != set(RECIPES):
        raise ValueError("both A09/A09S weight bindings are required")
    scaler_path = directory / "scaler_X1.npz"
    with scaler_path.open("xb") as stream:
        np.savez(
            stream, mean=mean, scale=scale,
            A09_weight_mean=np.asarray(weights["A09"], np.float32),
            A09S_weight_mean=np.asarray(weights["A09S"], np.float32),
            A09_scored_rows=np.int64(scored_rows["A09"]),
            A09S_scored_rows=np.int64(scored_rows["A09S"]),
        )
    binding = {
        "representation": "X1", "dimensions": INPUT_SIZE,
        "base_membership_sha256": base_membership_sha256,
        "feature_engine_sha256": feature_engine_sha256,
        "all_base_rows": True,
        "recipes": list(RECIPES),
        "s4_affects_scaler": False,
        "scored_rows": {key: int(value) for key, value in scored_rows.items()},
    }
    write_json(directory / "binding.json", binding, exclusive=True)
    marker = {"status": "complete", "files_sha256": completed_files(
        directory, ("scaler_X1.npz", "binding.json"),
    )}
    write_json(marker_path, marker, exclusive=True)
    return marker


def require_execution_gates() -> tuple[dict, dict, dict]:
    """Recheck immutable scientific permission before any data path is resolved."""
    candidate = inspect_candidate()
    if candidate["policy_status"] != "registered" or candidate["native_status"] != "x1_abi_declared":
        raise PermissionError("shared admission/native X1 compatibility is not ready")
    freeze, authorization = json.loads(FREEZE.read_text()), json.loads(AUTHORIZATION.read_text())
    if (file_hash(FREEZE) != authorization.get("freeze_sha256")
            or freeze.get("config_sha256") != candidate["config_sha256"]
            or authorization.get("run_permission") is not True
            or authorization.get("data_access_permission") is not True
            or authorization.get("screen_permission") is not False):
        raise PermissionError("A09/A09S freeze/authorization changed")
    return candidate, freeze, authorization


def load_shared_x1_scaler(directory: Path | str, *, recipe: str):
    if recipe not in RECIPES:
        raise ValueError("unknown X1 recipe")
    root = Path(directory)
    marker = json.loads((root / "complete.json").read_text(encoding="utf-8"))
    for name, digest in marker.get("files_sha256", {}).items():
        if file_hash(root / name) != digest:
            raise ValueError("frozen X1 scaler artifact changed")
    binding = json.loads((root / "binding.json").read_text(encoding="utf-8"))
    if (binding.get("representation") != "X1" or binding.get("dimensions") != INPUT_SIZE
            or binding.get("all_base_rows") is not True
            or binding.get("s4_affects_scaler") is not False
            or binding.get("recipes") != list(RECIPES)):
        raise ValueError("X1 scaler reuse binding changed")
    with np.load(root / "scaler_X1.npz", allow_pickle=False) as saved:
        expected = {"mean", "scale", "A09_weight_mean", "A09S_weight_mean",
                    "A09_scored_rows", "A09S_scored_rows"}
        if set(saved.files) != expected:
            raise ValueError("unexpected X1 scaler inventory")
        mean, scale = saved["mean"].copy(), saved["scale"].copy()
        weight_mean = saved[f"{recipe}_weight_mean"].copy()
    if (mean.shape != (INPUT_SIZE,) or scale.shape != (INPUT_SIZE,)
            or weight_mean.shape != (2,) or any(value.dtype != np.float32
                                                  for value in (mean, scale, weight_mean))
            or np.any(scale <= 0) or np.any(weight_mean <= 0)
            or not all(np.isfinite(value).all() for value in (mean, scale, weight_mean))):
        raise ValueError("invalid frozen X1 scaler")
    return (mean, scale), weight_mean, binding


def load_x0_scaler() -> tuple[np.ndarray, np.ndarray]:
    """Reuse the exact all-row Base6144 X0 scaler from the original clean run."""
    path = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/base_meta/scaler.npz"
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != {"mean", "scale", "weight_mean"}:
            raise ValueError("unexpected frozen X0 scaler inventory")
        mean, scale = saved["mean"].copy(), saved["scale"].copy()
    if (mean.shape != (112,) or scale.shape != (112,)
            or mean.dtype != np.float32 or scale.dtype != np.float32
            or np.any(scale <= 0) or not np.isfinite(mean).all() or not np.isfinite(scale).all()):
        raise ValueError("invalid frozen X0 scaler")
    return mean, scale


def load_scale_gate():
    from .research_scale import ScaleGate

    path = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/gate/model.npz"
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != {"mean", "scale", "coefficients", "intercept"}:
            raise ValueError("unexpected frozen gate inventory")
        return ScaleGate(*(saved[name].copy() for name in
                           ("mean", "scale", "coefficients", "intercept")))


def load_base_model(directory: Path | str, *, recipe: str, model_name: str,
                    device: str | torch.device = "cpu") -> X1GRU:
    model = _load_completed_base_fit(
        Path(directory), recipe=recipe, model_name=model_name, device=device,
    )
    if model is None:
        raise FileNotFoundError(f"missing completed {recipe}/{model_name} fit")
    return model.eval()


def routed_x1_specialist_predictions(
    raw: np.ndarray,
    scaled_x1: np.ndarray,
    gate,
    specialists: Sequence,
) -> tuple[int, np.ndarray]:
    """All specialists warm on rows0..98; only the predicted route advances later."""
    raw = np.asarray(raw)
    values = np.asarray(scaled_x1)
    if (raw.shape != (SEQUENCE_LENGTH, 112) or raw.dtype != np.float32
            or values.shape != (SEQUENCE_LENGTH, INPUT_SIZE) or values.dtype != np.float32
            or not np.isfinite(raw).all() or not np.isfinite(values).all()
            or len(specialists) != 4):
        raise ValueError("complete finite raw112/X1 and four specialists are required")
    route = gate.route(raw)
    states = []
    for specialist in specialists:
        warmup, state = specialist.forward_chunk(values[:WARMUP_STEPS])
        warmup = np.asarray(warmup)
        if (warmup.shape != (WARMUP_STEPS, 2) or warmup.dtype != np.float32
                or not np.isfinite(warmup).all()):
            raise ValueError("invalid X1 specialist warmup")
        states.append(state)
    tail, _ = specialists[route].forward_chunk(values[WARMUP_STEPS:], states[route])
    tail = np.asarray(tail)
    if (tail.shape != (SEQUENCE_LENGTH - WARMUP_STEPS, 2)
            or tail.dtype != np.float32 or not np.isfinite(tail).all()):
        raise ValueError("invalid selected X1 specialist tail")
    result = np.zeros((SEQUENCE_LENGTH, 2), np.float32)
    result[WARMUP_STEPS:] = tail
    return route, result


def generate_meta_predictions(
    reader,
    ordered_ids: Sequence[int],
    scaler,
    gate,
    predictors: Mapping[str, object],
    directory: Path | str,
    *,
    check=lambda: None,
) -> str:
    """Persist immutable native G/E predictions in the common MetaView format."""
    if set(predictors) != set(MODEL_NAMES):
        raise ValueError("five fixed X1 native predictors required")
    ids = [int(value) for value in ordered_ids]
    output = Path(directory)
    from .research_scale_experiment import verify_meta_predictions
    if (output / "manifest.json").exists():
        return verify_meta_predictions(output, ids)
    output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for index, seq_ix in enumerate(ids):
        check()
        raw, _, _ = reader(seq_ix)
        x1 = expanded_features(raw, "X1")
        x1 = np.ascontiguousarray((x1 - scaler[0]) / scaler[1], dtype=np.float32)
        global_prediction = np.asarray(predictors["G"](x1))
        if (global_prediction.shape != (SEQUENCE_LENGTH, 2)
                or global_prediction.dtype != np.float32
                or not np.isfinite(global_prediction).all()):
            raise ValueError("invalid native X1 Global prediction")
        route, specialist = routed_x1_specialist_predictions(
            raw, x1, gate, [predictors[name] for name in MODEL_NAMES[1:]],
        )
        path = output / f"{index}.npz"
        with path.open("xb") as stream:
            np.savez(stream, seq_ix=np.int64(seq_ix), route=np.int64(route),
                     global_prediction=global_prediction, specialist=specialist)
        hashes[path.name] = file_hash(path)
    write_json(output / "manifest.json", {
        "seq_ix": ids, "files_sha256": hashes,
        "routing": "predicted raw112 prefix0..98; all X1 E warmup then selected tail",
        "native_only": True,
    }, exclusive=True)
    return verify_meta_predictions(output, ids)


def generate_noe_predictions(source_directory: Path | str, ordered_ids: Sequence[int],
                             directory: Path | str, *, check=lambda: None) -> str:
    """Keep route/G bytes and force only E2 to exact float32 zero."""
    from .research_scale_experiment import verify_meta_predictions

    ids = [int(value) for value in ordered_ids]
    source, output = Path(source_directory), Path(directory)
    source_sha = verify_meta_predictions(source, ids)
    if (output / "manifest.json").exists():
        return verify_meta_predictions(output, ids)
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    hashes = {}
    for index, seq_ix in enumerate(ids):
        check()
        source_path = source / f"{index}.npz"
        if file_hash(source_path) != manifest["files_sha256"][source_path.name]:
            raise ValueError("source X1 Meta prediction changed")
        with np.load(source_path, allow_pickle=False) as saved:
            if int(saved["seq_ix"]) != seq_ix:
                raise ValueError("source X1 Meta order changed")
            target = output / source_path.name
            with target.open("xb") as stream:
                np.savez(stream, seq_ix=np.int64(seq_ix), route=saved["route"],
                         global_prediction=saved["global_prediction"],
                         specialist=np.zeros((SEQUENCE_LENGTH, 2), np.float32))
        hashes[target.name] = file_hash(target)
    write_json(output / "manifest.json", {
        "seq_ix": ids, "files_sha256": hashes,
        "routing": "same predicted route and G; E channels forced zero",
        "source_manifest_sha256": source_sha,
    }, exclusive=True)
    return verify_meta_predictions(output, ids)


def _residual_config(config: Mapping) -> dict:
    neural = config["neural"]
    return {
        "neural_training": {
            "learning_rate": neural["learning_rate"],
            "betas": neural["betas"], "epsilon": neural["epsilon"],
            "weight_decay": neural["weight_decay_ndim_ge_2"],
            "amsgrad": neural["amsgrad"], "foreach": neural["foreach"],
            "fused": neural["fused"],
        },
        "linear_control": {"ridge_lambda": float(config["residual"]["ridge_lambda"])},
    }


def cross_fit_residual_variants(
    candidate: Mapping,
    reader,
    prediction_directories: Mapping[str, Path | str],
    output_dir: Path | str,
    *,
    recipe: str,
    native_library: Path | str,
    device: str | torch.device = "cuda",
    check=lambda: None,
) -> dict:
    """Run full/noE four-fold OOF with reusable R/LIN fit primitives."""
    if recipe not in RECIPES or set(prediction_directories) != {"full", "noE"}:
        raise ValueError("both full/noE OOF variants are required")
    from .research_scale_experiment import SequenceView, cross_fit_meta
    from .research_shared import fit_or_load_residual_pair

    x0_scaler = load_x0_scaler()
    meta = candidate["memberships"]["meta"]
    scaled_meta = SequenceView(reader, meta, scaler=x0_scaler, check=check)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    results = {}
    for variant in ("full", "noE"):
        check()
        output = root / variant
        result_path = output / "result.json"
        if result_path.exists():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if any(file_hash(output / f"{name}.npy") != result["prediction_sha256"][name]
                   for name in ("R", "LIN")):
                raise ValueError("completed X1 OOF predictions changed")
            results[variant] = result
            continue

        def fit_pair(view, directory):
            return fit_or_load_residual_pair(
                view, Path(directory) / "models", _residual_config(candidate["config"]),
                device=device, native_library=Path(native_library), check=check,
            )

        results[variant] = cross_fit_meta(
            candidate,
            scaled_meta,
            Path(prediction_directories[variant]),
            output,
            fit_pair,
            gate_fn=lambda scores: {
                "status": "diagnostic_only",
                "negative_meta_does_not_skip_final_or_benchmark": True,
                "screen_permission": False,
                "scores_bound": canonical_hash(scores),
            },
            diagnostic=True,
            recover=output.exists(),
        )
    marker = {
        "status": "complete", "recipe": recipe,
        "files_sha256": {
            f"{variant}/result.json": file_hash(root / variant / "result.json")
            for variant in ("full", "noE")
        },
    }
    marker_path = root / "complete.json"
    if marker_path.exists():
        if json.loads(marker_path.read_text(encoding="utf-8")) != marker:
            raise ValueError("completed X1 OOF marker changed")
    else:
        write_json(marker_path, marker, exclusive=True)
    return results


def fit_final_residual_variants(
    candidate: Mapping,
    reader,
    prediction_directories: Mapping[str, Path | str],
    output_dir: Path | str,
    *,
    recipe: str,
    native_library: Path | str,
    device: str | torch.device = "cuda",
    check=lambda: None,
) -> dict:
    """Unconditional final Meta2048 full/noE fit; Meta sign never skips it."""
    if recipe not in RECIPES or set(prediction_directories) != {"full", "noE"}:
        raise ValueError("both full/noE final variants are required")
    from .research_scale_experiment import MetaView, SequenceView, verify_meta_predictions
    from .research_shared import fit_or_load_residual_pair

    meta = candidate["memberships"]["meta"]
    scaled_meta = SequenceView(reader, meta, scaler=load_x0_scaler(), check=check)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    files = {}
    for variant in ("full", "noE"):
        check()
        predictions = Path(prediction_directories[variant])
        verify_meta_predictions(predictions, meta)
        view = MetaView(scaled_meta, predictions, meta, meta)
        view.fit_weight_mean()
        directory = root / variant
        fit_or_load_residual_pair(
            view, directory, _residual_config(candidate["config"]), device=device,
            native_library=Path(native_library), check=check,
        )
        marker = directory / "pair_complete.json"
        files[f"{variant}/pair_complete.json"] = file_hash(marker)
    result = {
        "status": "complete", "recipe": recipe,
        "unconditional_after_meta": True, "files_sha256": files,
    }
    marker_path = root / "complete.json"
    if marker_path.exists():
        if json.loads(marker_path.read_text(encoding="utf-8")) != result:
            raise ValueError("completed X1 final marker changed")
    else:
        write_json(marker_path, result, exclusive=True)
    return result


def _load_final_predictors(stack: ExitStack, *, recipe: str, variant: str):
    """Load one immutable final R/LIN pair through the single native R32 ABI."""
    if recipe not in RECIPES or variant not in ("full", "noE"):
        raise ValueError("invalid X1 final predictor identity")
    from .research_gru import GENERIC_LIBRARY, NativeResidualGRUPredictor
    from .research_residual import ResidualGRU
    from .research_shared import _load_linear

    directory = EVIDENCE / recipe / "final" / variant
    marker = _read_json(directory / "pair_complete.json")
    for name, digest in marker.get("files_sha256", {}).items():
        if file_hash(directory / name) != digest:
            raise ValueError("completed X1 final residual artifact changed")
    residual = []
    for head in (0, 1):
        checkpoint = directory / f"R{head}.pt"
        record = _read_json(directory / f"R{head}.json")
        if record.get("checkpoint_sha256") != file_hash(checkpoint):
            raise ValueError("X1 final residual checkpoint binding changed")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = ResidualGRU(head, 17)
        model.load_state_dict(saved["model"], strict=True)
        predictor = NativeResidualGRUPredictor(model.eval(), library=GENERIC_LIBRARY)
        stack.callback(predictor.close)
        residual.append(predictor)
    return residual, _load_linear(directory / "LIN.npz")


def _sequence_moments(targets, prediction, mask):
    from .metric import GlobalWeightedPearson
    from .research import MOMENT_NAMES

    metric = GlobalWeightedPearson()
    metric.update(targets, prediction, mask)
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES]), metric.rows


def _metric_from_moments(moments: np.ndarray, rows: np.ndarray) -> dict:
    from .research import bootstrap_scores

    values = bootstrap_scores(moments, np.arange(len(moments))[None, :])[0]
    if not np.isfinite(values).all():
        raise ValueError("undefined A09/A09S U512 metric")
    return {
        "wp_t0": float(values[0]), "wp_t1": float(values[1]),
        "wp": float(values.mean()), "rows": int(np.sum(rows)),
        "undefined_targets": [], "sequence_count": len(moments),
    }


def _run_u512(candidate: Mapping, authorization: Mapping, lease, *, recipe: str) -> dict:
    """Evaluate R, LIN and their no-E controls on exact ordered U512 once."""
    if recipe not in RECIPES:
        raise ValueError("unknown X1 benchmark recipe")
    if _completed_stage(f"{recipe}_final") is None:
        raise PermissionError(f"{recipe} final fits must complete before U512")
    from .research import MOMENT_NAMES, paired_comparison
    from .research_gru import GENERIC_LIBRARY, make_generic_predictor
    from .research_residual import corrected_prediction, predict_linear_residual, residual_features
    from .research_scale_compare import ExactReader

    ordered = list(candidate["comparison"]["ordered_seq_ix"])
    membership_sha = candidate["comparison"]["membership_sha256"]
    if (canonical_hash(ordered) != membership_sha
            or authorization.get("comparison_membership_sha256") != membership_sha
            or authorization.get("comparison_permission") is not True
            or authorization.get("u512_scoring_permission") is not True):
        raise PermissionError("exact ordered U512 authorization required")
    benchmark = EVIDENCE / recipe / "benchmark"
    result_path = benchmark / "result.json"
    if result_path.exists():
        result = _read_json(result_path)
        if (result.get("status") != "complete"
                or result.get("membership_sha256") != membership_sha
                or result.get("freeze_sha256") != file_hash(FREEZE)
                or result.get("authorization_sha256") != file_hash(AUTHORIZATION)):
            raise ValueError("saved X1 benchmark differs from the authorized binding")
        return result

    variants = BENCHMARK_VARIANTS[recipe]
    benchmark.mkdir(parents=True, exist_ok=True)
    variants_root = benchmark / "variants"
    variants_root.mkdir(exist_ok=True)
    progress_path = benchmark / "progress.json"
    progress = _read_json(progress_path) if progress_path.exists() else {"next_index": 0}
    next_index = int(progress.get("next_index", -1))
    if not 0 <= next_index <= len(ordered):
        raise ValueError("invalid X1 U512 progress")
    mode = "r+" if progress_path.exists() else "w+"
    shape = (len(ordered), SEQUENCE_LENGTH, 2)
    predictions, moments = {}, {}
    rows = np.lib.format.open_memmap(
        benchmark / "rows.npy", mode=mode, dtype=np.int64, shape=(len(ordered),),
    )
    for name in variants:
        directory = variants_root / name
        directory.mkdir(exist_ok=True)
        predictions[name] = np.lib.format.open_memmap(
            directory / "predictions.npy", mode=mode, dtype=np.float32, shape=shape,
        )
        moments[name] = np.lib.format.open_memmap(
            directory / "moments.npy", mode=mode, dtype=np.float64,
            shape=(len(ordered), len(MOMENT_NAMES), 2),
        )
    protocol = {
        "evaluation": {"seq_ix": ordered},
        "source_binding": authorization["source_binding"],
    }
    reader = ExactReader(protocol, candidate["memberships"]["meta"])
    scaler, _, _ = load_shared_x1_scaler(EVIDENCE / "shared_scaler", recipe=recipe)
    x0_scaler = load_x0_scaler()
    gate = load_scale_gate()
    base_predictors = {}
    try:
        with ExitStack() as stack:
            for model_name in MODEL_NAMES:
                model = load_base_model(
                    EVIDENCE / recipe / "base" / model_name,
                    recipe=recipe, model_name=model_name, device="cpu",
                )
                predictor = make_generic_predictor(
                    model, library=GENERIC_LIBRARY, parity_steps=SEQUENCE_LENGTH,
                )
                stack.callback(predictor.close)
                base_predictors[model_name] = predictor
            residual, linear = {}, {}
            for source in ("full", "noE"):
                residual[source], linear[source] = _load_final_predictors(
                    stack, recipe=recipe, variant=source,
                )
            for index in range(next_index, len(ordered)):
                lease.check()
                seq_ix = ordered[index]
                raw, targets, mask = reader(seq_ix)
                x1 = np.ascontiguousarray(
                    (expanded_features(raw, "X1") - scaler[0]) / scaler[1],
                    dtype=np.float32,
                )
                scaled_raw = np.ascontiguousarray(
                    (raw - x0_scaler[0]) / x0_scaler[1], dtype=np.float32,
                )
                global_prediction = np.asarray(base_predictors["G"](x1))
                route, selected = routed_x1_specialist_predictions(
                    raw, x1, gate, [base_predictors[name] for name in MODEL_NAMES[1:]],
                )
                for source, prefix in (("full", recipe), ("noE", f"{recipe}-NOE")):
                    specialist = selected if source == "full" else np.zeros_like(selected)
                    features = residual_features(
                        scaled_raw, route, global_prediction, specialist,
                    )
                    prediction = global_prediction.copy()
                    for head, native in enumerate(residual[source]):
                        correction, _ = native.forward_chunk(features)
                        prediction = corrected_prediction(prediction, correction, head)
                    linear_prediction = predict_linear_residual(linear[source], features)
                    for name, value in ((prefix, prediction),
                                        (f"{prefix}-LIN", linear_prediction)):
                        if (value.shape != (SEQUENCE_LENGTH, 2)
                                or value.dtype != np.float32
                                or not np.isfinite(value).all()):
                            raise ValueError("invalid X1 U512 prediction")
                        predictions[name][index] = value
                        packed, sequence_rows = _sequence_moments(targets, value, mask)
                        moments[name][index] = packed
                        rows[index] = sequence_rows
                if (index + 1) % 8 == 0 or index + 1 == len(ordered):
                    rows.flush()
                    for name in variants:
                        predictions[name].flush()
                        moments[name].flush()
                    _replace_json(progress_path, {
                        "next_index": index + 1, "last_seq_ix": seq_ix,
                    })
    finally:
        reader.close()
    if (not np.all(rows == SEQUENCE_LENGTH - WARMUP_STEPS)
            or int(np.sum(rows, dtype=np.int64)) != candidate["comparison"]["scored_rows"]):
        raise ValueError("X1 U512 scored-row coverage changed")

    control = _local(candidate["config"]["comparison"]["control_directory"])
    control_metrics = _read_json(control / "metrics.json")
    metrics, comparisons, deltas = {}, {}, {}
    for name in variants:
        directory = variants_root / name
        expected_moments, expected_rows = np.asarray(moments[name]), np.asarray(rows)
        moments_path = directory / "moments.npz"
        if moments_path.exists():
            with np.load(moments_path, allow_pickle=False) as saved:
                if (not np.array_equal(saved["seq_ix"], np.asarray(ordered, np.int64))
                        or not np.array_equal(saved["moments"], expected_moments)
                        or not np.array_equal(saved["rows"], expected_rows)
                        or list(saved["names"]) != list(MOMENT_NAMES)):
                    raise ValueError("saved X1 U512 moments changed")
        else:
            with moments_path.open("xb") as stream:
                np.savez(stream, seq_ix=np.asarray(ordered, np.int64),
                         moments=expected_moments, rows=expected_rows,
                         names=np.asarray(MOMENT_NAMES))
        metrics[name] = _metric_from_moments(expected_moments, expected_rows)
        metrics[name].update({
            "processed_rows": len(ordered) * SEQUENCE_LENGTH,
            "membership_sha256": membership_sha,
            "predictions_sha256": file_hash(directory / "predictions.npy"),
            "moments_sha256": file_hash(moments_path),
        })
        metrics_path = directory / "metrics.json"
        if metrics_path.exists():
            if _read_json(metrics_path) != metrics[name]:
                raise ValueError("saved X1 U512 metrics changed")
        else:
            write_json(metrics_path, metrics[name], exclusive=True)
        comparisons[name] = paired_comparison(directory, control)
        deltas[name] = {
            key: metrics[name][key] - control_metrics[key]
            for key in ("wp_t0", "wp_t1", "wp")
        }
    for mapping in (predictions, moments):
        for value in mapping.values():
            value.flush()
            handle = getattr(value, "_mmap", None)
            if handle is not None:
                handle.close()
    rows.flush()
    handle = getattr(rows, "_mmap", None)
    if handle is not None:
        handle.close()
    lease.check()
    result = {
        "schema": "x1_specialists_u512_v1", "status": "complete",
        "recipe": recipe, "cohort": "U512", "development_reused": True,
        "membership_sha256": membership_sha, "sequence_count": len(ordered),
        "processed_rows": len(ordered) * SEQUENCE_LENGTH,
        "scored_rows": candidate["comparison"]["scored_rows"],
        "metrics": metrics, "deltas": deltas, "paired_bootstrap": comparisons,
        "control": {
            "recipe": candidate["comparison"]["control"]["recipe"],
            "directory": candidate["config"]["comparison"]["control_directory"],
            "metrics": control_metrics,
        },
        "meta": _read_json(EVIDENCE / recipe / "oof" / "complete.json"),
        "freeze_sha256": file_hash(FREEZE),
        "authorization_sha256": file_hash(AUTHORIZATION),
        "native_library_sha256": file_hash(GENERIC_LIBRARY),
        "resources": lease.health_snapshot(),
    }
    write_json(result_path, result, exclusive=True)
    return result


def _format_number(value: float) -> str:
    return f"{value:.6f}".replace("-", "−").replace(".", ",")


def _parse_published_mean(row: str) -> float:
    columns = row.split("|")
    if len(columns) < 7:
        raise ValueError("invalid model_results row")
    value = columns[5].strip().replace("**", "").replace(",", ".")
    return float(value)


def _model_results_control(lines: Sequence[str]) -> tuple[str, float]:
    header_prefix = ("| Модель / рецепт | Этап · выборка | WP t0 | WP t1 | "
                     "Средний WP | Δ к ")
    header_suffix = " | Submissions | Итог |"
    headers = [line for line in lines
               if line.startswith(header_prefix) and line.endswith(header_suffix)]
    if len(headers) != 1:
        raise ValueError("model_results must retain one canonical table")
    control_label = headers[0][len(header_prefix):-len(header_suffix)].strip()
    if not control_label:
        raise ValueError("model_results control label is empty")
    control_rows = []
    for line in lines:
        columns = line.split("|")
        if len(columns) < 8 or "U512 · план" in line:
            continue
        value = columns[6].strip().replace("**", "").replace("−", "-")
        try:
            delta = float(value.replace(",", "."))
        except ValueError:
            continue
        if abs(delta) < 0.5e-6:
            control_rows.append(line)
    if len(control_rows) != 1 or control_label not in control_rows[0].split("|")[1]:
        raise ValueError("model_results must retain one matching zero-delta control row")
    return control_label, _parse_published_mean(control_rows[0])


def _publish_u512(result: Mapping, lease, *, recipe: str) -> dict:
    if (result.get("status") != "complete" or result.get("recipe") != recipe
            or result.get("membership_sha256")
            != load_config()["sources"]["comparison_membership_sha256"]):
        raise ValueError("complete exact X1 U512 result required")
    labels = {
        recipe: ("A09: G/E GRU(448,64,2), X1" if recipe == "A09"
                 else "A09S: A09 с S4-mask"),
        f"{recipe}-NOE": ("A09-NOE: GX1 без специалистов" if recipe == "A09"
                          else "A09S-NOE: GX1-S4 без специалистов"),
    }
    document = ROOT / "docs/model_results.md"
    with lease.pool.document_lock("model_results"):
        text = document.read_text(encoding="utf-8")
        lines = text.splitlines()
        control_label, displayed_control_mean = _model_results_control(lines)
        for name, label in labels.items():
            plan_prefix = f"| {label} |"
            plan_rows = [line for line in lines if line.startswith(plan_prefix)]
            score = result["metrics"][name]
            displayed_mean = float(f"{score['wp']:.6f}")
            delta = displayed_mean - displayed_control_mean
            link = (f"../artifacts/runs/x1_a09_a09s_20261103/{recipe}/benchmark/"
                    f"variants/{name}/metrics.json")
            replacement = (
                f"| [{label}]({link}) | U512 | {_format_number(score['wp_t0'])} | "
                f"{_format_number(score['wp_t1'])} | **{_format_number(score['wp'])}** | "
                f"**{_format_number(delta)}** |  | Сопоставимый development-результат; "
                f"Δ к {control_label} по отображаемому mean; paired CI к "
                f"{control_label} не рассчитывался |"
            )
            published = [line for line in lines
                         if line.startswith(f"| [{label}](")]
            if len(plan_rows) == 1 and "U512 · план" in plan_rows[0] and not published:
                lines.remove(plan_rows[0])
                separator_index = lines.index("|---|---|---:|---:|---:|---:|---|---|")
                insert_index = separator_index + 1
                while insert_index < len(lines):
                    row = lines[insert_index]
                    if not row.startswith("|") or "U512 · план" in row:
                        break
                    if _parse_published_mean(row) < displayed_mean:
                        break
                    insert_index += 1
                lines.insert(insert_index, replacement)
            elif not plan_rows and published == [replacement]:
                pass
            else:
                raise ValueError(f"expected one unchanged or exact published row: {label}")
        text = "\n".join(lines)
        temporary = document.with_suffix(f".md.{recipe.lower()}.tmp")
        temporary.write_text(text + ("" if text.endswith("\n") else "\n"),
                             encoding="utf-8", newline="\n")
        os.replace(temporary, document)
    result_path = EVIDENCE / recipe / "benchmark" / "result.json"
    marker = {
        "status": "published", "recipe": recipe,
        "result_sha256": file_hash(result_path),
        "model_results_sha256": file_hash(document),
        "rows": list(labels.values()),
    }
    write_json(EVIDENCE / recipe / "benchmark" / "publication.json",
               marker, exclusive=True)
    return marker


def _stage_benchmark(candidate: Mapping, authorization: Mapping, lease,
                     *, recipe: str) -> dict:
    stage = f"{recipe}_benchmark"
    if (completed := _completed_stage(stage)) is not None:
        return completed
    result = _run_u512(candidate, authorization, lease, recipe=recipe)
    publication_path = EVIDENCE / recipe / "benchmark" / "publication.json"
    if publication_path.exists():
        publication = _read_json(publication_path)
        if publication.get("result_sha256") != file_hash(
                EVIDENCE / recipe / "benchmark" / "result.json"):
            raise ValueError("X1 publication/result binding changed")
    else:
        publication = _publish_u512(result, lease, recipe=recipe)
    return _write_stage_marker(
        stage,
        (EVIDENCE / recipe / "benchmark" / "result.json", publication_path),
        recipe=recipe, benchmark_variants=list(BENCHMARK_VARIANTS[recipe]),
        health=lease.health_snapshot(), publication=publication,
    )


class _LeaseAdmission:
    authorized = True

    def __init__(self, lease):
        self.lease = lease

    def check(self):
        self.lease.check()


def acquire_stage(stage: str):
    """Use only the activated common pool; pending policy is never executable."""
    candidate, _, _ = require_execution_gates()
    stages = candidate["config"]["resources"]["stages"]
    if stage not in stages:
        raise ValueError("stage outside frozen x1_a09 scope")
    cuda = stage not in ("preparation", "A09_meta", "A09S_meta")
    from .research_parallel import WorkerPool
    return WorkerPool(candidate["policy_path"]).acquire(
        candidate["config"]["resources"]["worker_id"], stage, cuda=cuda,
    )


def open_base_meta_reader(candidate: Mapping, authorization: Mapping, lease):
    from .research_scale_io import BaseMetaReader

    memberships = {
        role: candidate["memberships"][role] for role in ("base", "meta")
    }
    return BaseMetaReader(memberships, dict(authorization), _LeaseAdmission(lease))


def _stage_marker(stage: str) -> Path:
    return EVIDENCE / "stages" / f"{stage}.complete.json"


def _completed_stage(stage: str) -> dict | None:
    path = _stage_marker(stage)
    if not path.exists():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "complete" or value.get("stage") != stage:
        raise ValueError("invalid completed X1 stage marker")
    for name, digest in value.get("files_sha256", {}).items():
        artifact = EVIDENCE / name
        if not artifact.is_file() or file_hash(artifact) != digest:
            raise ValueError(f"completed X1 stage artifact changed: {name}")
    return value


def _write_stage_marker(stage: str, files: Iterable[Path], **details) -> dict:
    marker_path = _stage_marker(stage)
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    value = {
        "status": "complete", "stage": stage,
        "files_sha256": {
            path.relative_to(EVIDENCE).as_posix(): file_hash(path) for path in files
        },
        **details,
    }
    write_json(marker_path, value, exclusive=True)
    return value


def _stage_preparation(candidate: Mapping, lease) -> dict:
    stage = "preparation"
    if (completed := _completed_stage(stage)) is not None:
        return completed
    from .research_gru import GENERIC_LIBRARY, check_generic_synthetic_parity

    lease.check()
    parity = check_generic_synthetic_parity(
        X1GRU(17), library=GENERIC_LIBRARY, steps=SEQUENCE_LENGTH,
    )
    if parity.get("status") != "passed" or parity.get("shape") != [448, 64, 2, 2]:
        raise ValueError("A09 preparation native parity failed")
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    record = EVIDENCE / "native_binding.json"
    write_json(record, {
        "status": "complete", "library": GENERIC_LIBRARY.relative_to(ROOT).as_posix(),
        "library_sha256": file_hash(GENERIC_LIBRARY),
        "build_sha256": file_hash(GENERIC_LIBRARY.with_suffix(".build.json")),
        "parity": parity,
        "health": lease.health_snapshot(),
    }, exclusive=True)
    return _write_stage_marker(stage, (record,), health=lease.health_snapshot())


def _stage_base(candidate: Mapping, reader, lease, *, recipe: str) -> dict:
    stage = f"{recipe}_base"
    if (completed := _completed_stage(stage)) is not None:
        return completed
    if _completed_stage("preparation") is None:
        raise PermissionError("native preparation must complete before X1 fits")
    base = candidate["memberships"]["base"]
    scaler_root = EVIDENCE / "shared_scaler"
    if not (scaler_root / "complete.json").exists():
        if recipe != "A09":
            raise PermissionError("A09 must freeze the shared X1 scaler before A09S")
        scaler, weights, scored = fit_x1_scaler(reader, base, check=lease.check)
        persist_shared_x1_scaler(
            scaler_root, scaler, weights, scored,
            base_membership_sha256=canonical_hash(base),
            feature_engine_sha256=file_hash(ROOT / "src/alpha_connectome/research.py"),
        )
    scaler, weight_mean, binding = load_shared_x1_scaler(scaler_root, recipe=recipe)
    if (binding["base_membership_sha256"] != canonical_hash(base)
            or binding["feature_engine_sha256"] != file_hash(
                ROOT / "src/alpha_connectome/research.py"
            )):
        raise ValueError("shared X1 scaler input/engine binding changed")
    from .research_gru import GENERIC_LIBRARY, check_generic_synthetic_parity

    files = [scaler_root / "complete.json"]
    for model_name in MODEL_NAMES:
        ids = base_training_ids(base, candidate["labels"], model_name)
        view = X1SequenceView(
            reader, ids, scaler, weight_mean, recipe=recipe,
            supervised=True, check=lease.check,
        )
        directory = EVIDENCE / recipe / "base" / model_name
        fit_or_load_base_model(
            view, ids, directory, recipe=recipe, model_name=model_name,
            device="cuda", check=lease.check,
            native_parity=lambda model: check_generic_synthetic_parity(
                model.cpu(), library=GENERIC_LIBRARY, steps=SEQUENCE_LENGTH,
            ),
        )
        files.append(directory / "complete.json")
    return _write_stage_marker(
        stage, files, recipe=recipe, model_count=5, health=lease.health_snapshot(),
    )


def _stage_meta(candidate: Mapping, reader, lease, *, recipe: str) -> dict:
    stage = f"{recipe}_meta"
    if (completed := _completed_stage(stage)) is not None:
        return completed
    if _completed_stage(f"{recipe}_base") is None:
        raise PermissionError(f"{recipe} Base fits must complete before Meta inference")
    from .research_gru import GENERIC_LIBRARY, make_generic_predictor

    scaler, _, _ = load_shared_x1_scaler(EVIDENCE / "shared_scaler", recipe=recipe)
    predictors = {}
    try:
        for model_name in MODEL_NAMES:
            model = load_base_model(
                EVIDENCE / recipe / "base" / model_name,
                recipe=recipe, model_name=model_name, device="cpu",
            )
            predictors[model_name] = make_generic_predictor(
                model, library=GENERIC_LIBRARY, parity_steps=SEQUENCE_LENGTH,
            )
        full = EVIDENCE / recipe / "meta_predictions/full"
        noe = EVIDENCE / recipe / "meta_predictions/noE"
        meta = candidate["memberships"]["meta"]
        generate_meta_predictions(
            reader, meta, scaler, load_scale_gate(), predictors, full, check=lease.check,
        )
        generate_noe_predictions(full, meta, noe, check=lease.check)
    finally:
        for predictor in predictors.values():
            predictor.close()
    files = (full / "manifest.json", noe / "manifest.json")
    return _write_stage_marker(
        stage, files, recipe=recipe, variants=["full", "noE"],
        health=lease.health_snapshot(),
    )


def _prediction_directories(recipe: str) -> dict[str, Path]:
    return {
        variant: EVIDENCE / recipe / "meta_predictions" / variant
        for variant in ("full", "noE")
    }


def _stage_oof(candidate: Mapping, reader, lease, *, recipe: str) -> dict:
    stage = f"{recipe}_oof"
    if (completed := _completed_stage(stage)) is not None:
        return completed
    if _completed_stage(f"{recipe}_meta") is None:
        raise PermissionError(f"{recipe} Meta predictions must complete before OOF")
    from .research_gru import GENERIC_LIBRARY

    root = EVIDENCE / recipe / "oof"
    cross_fit_residual_variants(
        candidate, reader, _prediction_directories(recipe), root,
        recipe=recipe, native_library=GENERIC_LIBRARY, device="cuda", check=lease.check,
    )
    files = (root / "complete.json", root / "full/result.json", root / "noE/result.json")
    return _write_stage_marker(
        stage, files, recipe=recipe, oof_fits=16, health=lease.health_snapshot(),
    )


def _stage_final(candidate: Mapping, reader, lease, *, recipe: str) -> dict:
    stage = f"{recipe}_final"
    if (completed := _completed_stage(stage)) is not None:
        return completed
    if _completed_stage(f"{recipe}_oof") is None:
        raise PermissionError(f"{recipe} OOF must complete before final Meta fit")
    from .research_gru import GENERIC_LIBRARY

    root = EVIDENCE / recipe / "final"
    fit_final_residual_variants(
        candidate, reader, _prediction_directories(recipe), root,
        recipe=recipe, native_library=GENERIC_LIBRARY, device="cuda", check=lease.check,
    )
    files = (root / "complete.json", root / "full/pair_complete.json",
             root / "noE/pair_complete.json")
    return _write_stage_marker(
        stage, files, recipe=recipe, final_fits=4,
        unconditional_after_meta=True, health=lease.health_snapshot(),
    )


def run_stage(stage: str) -> dict:
    """Run exactly one admitted A09/A09S stage."""
    candidate, _, authorization = require_execution_gates()
    with acquire_stage(stage) as lease:
        if stage == "preparation":
            return _stage_preparation(candidate, lease)
        recipe = "A09S" if stage.startswith("A09S_") else "A09"
        if stage == f"{recipe}_benchmark":
            return _stage_benchmark(candidate, authorization, lease, recipe=recipe)
        reader = open_base_meta_reader(candidate, authorization, lease)
        try:
            action = stage.removeprefix(recipe + "_")
            functions = {
                "base": _stage_base, "meta": _stage_meta,
                "oof": _stage_oof, "final": _stage_final,
            }
            if action not in functions:
                raise ValueError("unknown X1 stage")
            return functions[action](candidate, reader, lease, recipe=recipe)
        finally:
            reader.close()

