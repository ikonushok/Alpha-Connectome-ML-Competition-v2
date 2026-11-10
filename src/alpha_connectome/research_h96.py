"""A08 H96 scientific manifest and fail-closed preparation lifecycle.

The module imports Torch before any helper that imports PyArrow.  Inspection,
freeze and authorization read only repository metadata; they neither open the
external dataset nor create the future evidence directory.  Actual stages must
also consume a coordinator-issued ``h96_a08`` lease from the existing generic
worker pool.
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
from torch import nn

# Imports below may transitively import PyArrow. Torch must stay above them on
# Windows because the admitted worker relies on this DLL-load order.
from .research import canonical_hash, file_hash, utc_now, write_json
from .research_neural import make_optimizer


ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "docs/working_plans/scale_specialists_followup_20261102.md"

PROTOCOL_VERSION = "v1"
EXPERIMENT_ID = "h96_a08_v1"
RECIPE_ID = "A08"
SCHEMA_STEM = "h96_a08"
WORKER_ID = "h96_a08"
CONFIG = ROOT / "configs/experiment_h96_v1.toml"
FREEZE = ROOT / "configs/experiment_h96_v1.freeze.json"
AUTHORIZATION = ROOT / "configs/experiment_h96_v1.authorization.json"
LEAKAGE_REVIEW = ROOT / "configs/experiment_h96_v1.leakage_review.json"
VALIDATION_REVIEW = ROOT / "configs/experiment_h96_v1.validation_review.json"
EVIDENCE = ROOT / "artifacts/runs/h96_a08_20261103"
A15_R4_TRANSFER_FREEZE = ROOT / "configs/experiment_h96_a15_r4.source_transfer.freeze.json"
A15_R4_TRANSFER_AUTHORIZATION = ROOT / "configs/experiment_h96_a15_r4.source_transfer.authorization.json"
A15_R4_TRANSFER_LEAKAGE_REVIEW = ROOT / "configs/experiment_h96_a15_r4.source_transfer.leakage_review.json"
A15_R4_TRANSFER_VALIDATION_REVIEW = ROOT / "configs/experiment_h96_a15_r4.source_transfer.validation_review.json"

INPUT_SIZE = 112
HIDDEN_SIZE = 96
NUM_LAYERS = 2
OUTPUT_SIZE = 2
BASE_ROLES = ("G96", "E1", "E2", "E3", "E4")
VARIANTS = ("A08", "A08-NOE")
BENCHMARK_VARIANTS = ("A08", "A08-LIN", "A08-NOE", "A08-NOE-LIN")
MEMBERSHIP_SHA256 = "e1d32a7b8c87ec6ec4f7afb78ec0ec63c862a40edd2639df669ef5996081c7f8"
FOLDS_SHA256 = "30def6815be923654a24c4ce70a13eec61a8c68c29e7b39f31ba93793aaff82c"
U512_SHA256 = "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"


def select_protocol(version: str) -> None:
    """Select one explicit H96 protocol before any inspection or execution."""
    global PROTOCOL_VERSION, EXPERIMENT_ID, RECIPE_ID, SCHEMA_STEM, WORKER_ID, PLAN
    global CONFIG, FREEZE, AUTHORIZATION, LEAKAGE_REVIEW, VALIDATION_REVIEW, EVIDENCE
    global VARIANTS, BENCHMARK_VARIANTS
    if version not in ("v1", "v2", "a15", "a15r2", "a15r3", "a15r4"):
        raise ValueError(
            "H96 protocol must be v1, v2, a15, a15r2, a15r3 or a15r4"
        )
    semantic_version = "a15" if version in ("a15r2", "a15r3", "a15r4") else version
    suffix = {
        "a15r3": "a15_r3", "a15r4": "a15_r4",
    }.get(version, {"v1": "v1", "v2": "v2", "a15": "a15_v1"}[semantic_version])
    config = ROOT / f"configs/experiment_h96_{suffix}.toml"
    if not config.is_file():
        raise FileNotFoundError(config)
    document = tomllib.loads(config.read_text(encoding="utf-8-sig"))
    experiment = document.get("experiment", {})
    resources = document.get("resources", {})
    expected_id = (f"h96_a08_{suffix}" if semantic_version != "a15" else {
        "a15r3": "h96_a15_r3", "a15r4": "h96_a15_r4",
    }.get(version, "h96_a15_v1"))
    expected_recipe = {"v1": "A08", "v2": "A08-V2", "a15": "A15"}[
        semantic_version
    ]
    if (experiment.get("id") != expected_id
            or experiment.get("recipe") != expected_recipe
            or not isinstance(experiment.get("evidence"), str)
            or not isinstance(resources.get("worker_id"), str)):
        raise ValueError("H96 protocol identity/path binding changed")
    evidence = _local(experiment["evidence"])
    PROTOCOL_VERSION = semantic_version
    EXPERIMENT_ID = expected_id
    RECIPE_ID = expected_recipe
    SCHEMA_STEM = {
        "v1": "h96_a08", "v2": "h96_a08_v2",
        "a15": ({
            "a15r2": "h96_a15_r2", "a15r3": "h96_a15_r3",
            "a15r4": "h96_a15_r4",
        }.get(version, "h96_a15")),
    }[semantic_version]
    WORKER_ID = resources["worker_id"]
    CONFIG = config
    if version == "a15r2":
        prefix = ROOT / "configs/experiment_h96_a15_v1.r2"
        FREEZE = Path(str(prefix) + ".freeze.json")
        AUTHORIZATION = Path(str(prefix) + ".authorization.json")
        LEAKAGE_REVIEW = Path(str(prefix) + ".leakage_review.json")
        VALIDATION_REVIEW = Path(str(prefix) + ".validation_review.json")
    else:
        prefix = ROOT / f"configs/experiment_h96_{suffix}"
        FREEZE = prefix.with_suffix(".freeze.json")
        AUTHORIZATION = prefix.with_suffix(".authorization.json")
        LEAKAGE_REVIEW = prefix.with_suffix(".leakage_review.json")
        VALIDATION_REVIEW = prefix.with_suffix(".validation_review.json")
    EVIDENCE = evidence
    if semantic_version == "a15":
        PLAN = ROOT / "docs/working_plans/a15_validation_selected_h96_20261104.md"
        VARIANTS = ("A15", "A15-NOE")
        BENCHMARK_VARIANTS = ("A15", "A15-LIN", "A15-NOE", "A15-NOE-LIN")
    else:
        PLAN = ROOT / "docs/working_plans/scale_specialists_followup_20261102.md"
        VARIANTS = ("A08", "A08-NOE")
        BENCHMARK_VARIANTS = ("A08", "A08-LIN", "A08-NOE", "A08-NOE-LIN")


class H96GRU(nn.Module):
    """Exact A08 base model; training still uses research_neural.train_epoch."""

    context_steps = 0

    def __init__(self, seed: int = 17) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.gru = nn.GRU(
                INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, batch_first=True,
                bias=True, dropout=0.0, bidirectional=False,
                device="cpu", dtype=torch.float32,
            )
            self.head = nn.Linear(
                HIDDEN_SIZE, OUTPUT_SIZE, bias=True,
                device="cpu", dtype=torch.float32,
            )
        generator = torch.Generator(device="cpu").manual_seed(seed)
        bound = HIDDEN_SIZE ** -0.5
        with torch.no_grad():
            for layer in range(NUM_LAYERS):
                for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                    getattr(self.gru, f"{name}_l{layer}").uniform_(
                        -bound, bound, generator=generator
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

    def forward_chunk(self, values: torch.Tensor, state=None):
        if (values.ndim != 3 or values.shape[2] != INPUT_SIZE
                or values.dtype != torch.float32):
            raise ValueError("values must be float32 [batch,steps,112]")
        if state is None:
            state = self.initial_state(values.shape[0], values.device)
        expected = (NUM_LAYERS, values.shape[0], HIDDEN_SIZE)
        if state.shape != expected or state.dtype != torch.float32 or state.device != values.device:
            raise ValueError("state must be float32 [2,batch,96] on the input device")
        if values.shape[1] == 0:
            return values.new_empty((values.shape[0], 0, OUTPUT_SIZE)), state
        hidden, state = self.gru(values, state)
        return self.head(hidden), state

    def forward(self, values: torch.Tensor, state=None):
        return self.forward_chunk(values, state)


def initialized_model(seed: int = 17):
    if seed != 17:
        raise ValueError("A08 permits only seed17")
    model = H96GRU(seed)
    optimizer = make_optimizer(model, {
        "learning_rate": 0.001,
        "betas": [0.9, 0.999],
        "epsilon": 1e-8,
        "weight_decay": 0.0001,
        "amsgrad": False,
        "foreach": False,
        "fused": False,
    })
    return model, optimizer


def _read_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _replace_json(path: Path | str, value: dict) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    write_json(temporary, value)
    os.replace(temporary, path)


def _write_or_verify_json(path: Path | str, value: dict, message: str) -> None:
    path = Path(path)
    if path.exists():
        if _read_json(path) != value:
            raise ValueError(message)
    else:
        write_json(path, value, exclusive=True)


def _local(value: str | Path) -> Path:
    path = Path(value)
    path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("A08 binding leaves repository")
    return path


def _config() -> dict:
    return tomllib.loads(CONFIG.read_text(encoding="utf-8-sig"))


def _configured_train_path() -> str:
    """Resolve the lexical configured source path without opening the dataset."""
    from .paths import DEFAULT_CONFIG
    document = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8-sig"))
    root = Path(os.path.expanduser(document["data"]["root"]))
    if not root.is_absolute():
        root = DEFAULT_CONFIG.parent / root
    return str(Path(os.path.abspath(root)) / "train.parquet")


def _payload(document: dict, field: str) -> str:
    body = dict(document)
    expected = body.pop(field)
    if canonical_hash(body) != expected:
        raise ValueError(f"invalid canonical payload SHA: {field}")
    return expected


def _validate_recipe(config: dict) -> None:
    experiment = config.get("experiment", {})
    base = config.get("base", {})
    neural = config.get("neural", {})
    coverage = config.get("coverage", {})
    if (experiment.get("id") != EXPERIMENT_ID
            or experiment.get("recipe") != RECIPE_ID
            or tuple(experiment.get("variants", ())) != VARIANTS
            or experiment.get("seed") != 17):
        raise ValueError("unsupported A08 identity")
    if (tuple(base.get("roles", ())) != BASE_ROLES
            or "hidden=96" not in base.get("architecture", "")):
        raise ValueError("A08 requires five scratch H96 base models")
    required_neural = {
        "dtype": "float32", "initialization_device": "cpu", "seed": 17,
        "epochs": (14 if PROTOCOL_VERSION == "a15" else 3),
        "batch_sequences": 8, "chunk_steps": 256, "tbptt_detach": True,
        "gradient_accumulation": 1, "optimizer": "AdamW",
        "learning_rate": .001, "betas": [.9, .999], "epsilon": 1e-8,
        "weight_decay_ndim_ge_2": .0001, "weight_decay_bias": 0.,
        "amsgrad": False, "foreach": False, "fused": False,
        "scheduler": "none", "gradient_norm_clip": 1.,
        "gradient_norm_type": 2., "dropout": 0., "amp": False,
        "tf32": False, "deterministic_algorithms": True,
        "cudnn_benchmark": False, "intraop_threads": 4,
        "interop_threads": 4,
    }
    if any(neural.get(key) != value for key, value in required_neural.items()):
        raise ValueError("A08 neural profile N changed")
    if PROTOCOL_VERSION == "v1":
        if neural.get("checkpoint") != "fixed final epoch3":
            raise ValueError("A08-v1 checkpoint policy changed")
        if "checkpoint_compatibility" in config:
            raise ValueError("A08-v1 must not contain the v2 checkpoint policy")
    elif PROTOCOL_VERSION == "v2":
        checkpoint = config.get("checkpoint_compatibility", {})
        if (neural.get("checkpoint")
                != "latest epoch in [1,2,3] passing exact native H96 parity"
                or checkpoint != {
                    "candidate_epochs": [1, 2, 3],
                    "selection": "latest passing epoch; no metric participates",
                    "parity_steps": 20_000,
                    "atol": 2e-5,
                    "rtol": 2e-4,
                    "none_pass": "BLOCK before Meta",
                    "python_fallback": False,
                    "reuse_v1_checkpoint": False,
                }):
            raise ValueError("A08-v2 checkpoint compatibility policy changed")
    else:
        selection = config.get("epoch_selection", {})
        expected_selection = {
            "candidate_epochs": list(range(1, 15)),
            "membership_namespace": "A15-epoch-validation-v1",
            "validation_fraction_denominator": 5,
            "validation_count_rule": "floor(class_count/5), minimum1",
            "membership_order": "preserve frozen Base order after class-stratified SHA256 selection",
            "selection_metric": "pooled Global WP on whole EpochVal sequences",
            "selection_rule": "earliest epoch within paired one-standard-error of raw-best for mean,t0,t1",
            "bootstrap_repetitions": 1000,
            "bootstrap_seed": 17,
            "tie_break": "earliest epoch",
            "parity_steps": 20_000,
            "none_pass": "BLOCK before full-Base refit and Meta",
            "final_refit": "fresh seed17 on ordered full Base for selected epoch",
            "python_fallback": False,
        }
        if (neural.get("checkpoint") != "validation-selected epoch1..14 then fresh full-Base refit"
                or selection != expected_selection):
            raise ValueError("A15 epoch-selection policy changed")
    required_coverage = {
        "base_fits": (10 if PROTOCOL_VERSION == "a15" else 5),
        "oof_folds": 4, "oof_variants": 2,
        "oof_heads": 2, "residual_oof_fits": 16,
        "residual_final_fits": 4,
        "total_scientific_fits": (30 if PROTOCOL_VERSION == "a15" else 25),
        "negative_meta_skips_final_or_u512": False,
    }
    if any(coverage.get(key) != value for key, value in required_coverage.items()):
        raise ValueError("A08 coverage changed")
    if PROTOCOL_VERSION == "a15" and (
            coverage.get("base_selection_fits") != 5
            or coverage.get("base_refits") != 5):
        raise ValueError("A15 selection/refit coverage changed")
    expected_rows = ([
        "A08: G/E GRU(112,96,2)", "A08-NOE: G96 без специалистов",
    ] if PROTOCOL_VERSION == "v1" else ([
        "A08-V2: G/E GRU(112,96,2)",
        "A08-V2-NOE: G96 без специалистов",
    ] if PROTOCOL_VERSION == "v2" else [
        "A15: G/E H96, epoch selected on Base-only EpochVal",
        "A15-NOE: G96, epoch selected on Base-only EpochVal",
    ]))
    if coverage.get("publication_rows") != expected_rows:
        raise ValueError("A08 predeclared publication rows changed")
    resources = config.get("resources", {})
    if (resources.get("worker_id") != WORKER_ID
            or resources.get("cpu_threads") != 4
            or resources.get("max_worker_ram_bytes") != 12 * 1024**3
            or resources.get("max_worker_vram_bytes") != 6 * 1024**3
            or resources.get("max_worker_disk_bytes") != 32 * 1024**3
            or resources.get("timeouts_enabled") is not False):
        raise ValueError("A08 requested resource envelope changed")
    native = config.get("native", {})
    expected_seed17_parity_sha256 = (
        "08422e86747ea1cef55e26bd3fe922c4baaac676e5158dc480abdb73aa3334aa"
        if EXPERIMENT_ID == "h96_a15_r4" else
        "4154a157638d31878fe1504ef7b4bd6974211c73bdfb81949a91bfb7a40b9731"
    )
    if (native.get("library")
            != "artifacts/runs/native_gru_v2_20261103/native_gru_v2.dll"
            or native.get("build_metadata")
            != "artifacts/runs/native_gru_v2_20261103/native_gru_v2.build.json"
            or native.get("factory")
            != "alpha_connectome.research_gru.make_generic_predictor"
            or native.get("predictor") != "NativeParameterizedGRUPredictor"
            or native.get("interface")
            != "__call__; forward_chunk(x,state); parity; provenance; close"
            or native.get("parity_steps") != 20_000
            or native.get("h96_seed17_parameter_sha256")
            != "1bfe939c75248045e2d5677f3864aee064fc2c19bd75b96e8709d5a237dc2839"
            or native.get("h96_seed17_parity_evidence_sha256")
            != expected_seed17_parity_sha256):
        raise ValueError("A08 reviewed native interface binding changed")


def _validate_policy(config: dict, *, active: bool) -> dict:
    key = "active_policy" if active else "pending_policy"
    path = _local(config["resources"][key])
    policy = _read_json(path)
    worker_id = config["resources"]["worker_id"]
    worker = policy.get("workers", {}).get(worker_id)
    expected_stages = set(config["resources"]["requested_stages"])
    if (policy.get("schema") != "parallel_workers_v1"
            or policy.get("enforce_time_budgets") is not False
            or not isinstance(worker, dict)
            or worker.get("cpu_threads") != 4
            or worker.get("max_ram_bytes") != 12 * 1024**3
            or worker.get("max_vram_bytes") != 6 * 1024**3
            or worker.get("max_disk_bytes") != 32 * 1024**3
            or worker.get("output_directory") != config["experiment"]["evidence"]
            or set(worker.get("stages", {})) != expected_stages):
        raise ValueError(f"A08 {key} registration differs from requested envelope")
    if active and (policy.get("execution_enabled") is not True
                   or not str(policy.get("validation_status", "")).startswith("passed")):
        raise PermissionError("A08 active resource policy is not validated/enabled")
    pending_status = {
        "v1": "pending_a08_a09_admission_validation",
        "v2": "pending_a08_v2_admission_validation",
        "a15": ("pending_a15_r4_source_guard_validation"
                if EXPERIMENT_ID == "h96_a15_r4" else
                "pending_a15_admission_validation"),
    }[PROTOCOL_VERSION]
    if not active and (policy.get("execution_enabled") is not False
                       or policy.get("validation_status") != pending_status):
        raise ValueError("A08 pending resource policy has unexpected status")
    if active:
        from .research_parallel import WorkerPool
        WorkerPool(path)  # full structural/budget validation; no lease or telemetry
    return {"path": path, "sha256": file_hash(path), "worker": worker,
            "execution_enabled": policy["execution_enabled"],
            "validation_status": policy["validation_status"]}


def _inspect_native_binding(config: dict) -> dict:
    library = _local(config["native"]["library"])
    build_path = _local(config["native"]["build_metadata"])
    source = ROOT / "src/alpha_connectome/native_gru.cpp"
    wrapper = ROOT / "src/alpha_connectome/research_gru.py"
    builder = ROOT / "scripts/build_research_gru.py"
    parity_path = _local(config["native"]["h96_seed17_parity_evidence"])
    required = (library, build_path, source, wrapper, builder, parity_path)
    if any(not path.is_file() for path in required):
        raise FileNotFoundError("A08 versioned common native binding is incomplete")
    build = _read_json(build_path)
    hashes = {
        "library_sha256": file_hash(library),
        "build_metadata_sha256": file_hash(build_path),
        "native_source_sha256": file_hash(source),
        "python_wrapper_sha256": file_hash(wrapper),
        "builder_sha256": file_hash(builder),
        "h96_seed17_parity_evidence_sha256": file_hash(parity_path),
    }
    if (build.get("library_sha256") != hashes["library_sha256"]
            or build.get("source_sha256") != hashes["native_source_sha256"]
            or build.get("builder_sha256") != hashes["builder_sha256"]
            or hashes["h96_seed17_parity_evidence_sha256"]
            != config["native"]["h96_seed17_parity_evidence_sha256"]):
        raise ValueError("A08 native build metadata/source/library binding changed")
    parity = _read_json(parity_path)
    if (parity.get("status") != "passed"
            or parity.get("kind") != "synthetic_native_v2_parity"
            or parity.get("shape") != [112, 96, 2, 2]
            or parity.get("steps") != 20_000
            or parity.get("parameter_sha256")
            != config["native"]["h96_seed17_parameter_sha256"]
            or parity.get("library_sha256") != hashes["library_sha256"]
            or parity.get("python_source_sha256") != hashes["python_wrapper_sha256"]
            or parity.get("full_chunk_warmup_reset_causal") != "pass"):
        raise ValueError("A08 repeatable H96 seed17 parity binding changed")
    return {
        "status": "passed_repeatable_H96_factory_gate",
        "library": config["native"]["library"],
        "build_metadata": config["native"]["build_metadata"],
        "h96_seed17_parity_evidence": config["native"]["h96_seed17_parity_evidence"],
        **hashes,
    }


def inspect_protocol() -> dict:
    config = _config()
    _validate_recipe(config)
    split = _read_json(_local(config["reuse"]["split"]))
    folds = _read_json(_local(config["reuse"]["folds"]))
    labels = _read_json(_local(config["reuse"]["scale_labels"]))
    u512 = _read_json(_local(config["comparison"]["config"]))
    _payload(split, "payload_sha256")
    _payload(folds, "payload_sha256")
    _payload(u512, "payload_sha256")
    memberships = split.get("memberships", {})
    ordered_folds = [folds.get("folds", {}).get(str(index)) for index in range(4)]
    if ([len(memberships.get(name, ())) for name in ("base", "meta", "screen")]
            != [6144, 2048, 256]):
        raise ValueError("A08 requires exact original Base/Meta/Screen memberships")
    flat = [seq for name in ("base", "meta", "screen") for seq in memberships[name]]
    if len(flat) != len(set(flat)) or any(type(seq) is not int for seq in flat):
        raise ValueError("training memberships overlap or contain non-integer ids")
    if (split.get("membership_sha256") != MEMBERSHIP_SHA256
            or folds.get("split_membership_sha256") != MEMBERSHIP_SHA256
            or folds.get("folds_sha256") != FOLDS_SHA256
            or any(not isinstance(part, list) or len(part) != 512 for part in ordered_folds)
            or len(set(sum(ordered_folds, []))) != 2048
            or set(sum(ordered_folds, [])) != set(memberships["meta"])):
        raise ValueError("A08 split/folds binding changed")
    label_map = labels.get("labels", labels)
    if any(str(seq) not in label_map for seq in memberships["base"]):
        raise ValueError("A08 Base scale labels are incomplete")
    comparison_ids = u512.get("ordered_seq_ix", [])
    if (u512.get("membership_sha256") != U512_SHA256
            or len(comparison_ids) != 512
            or u512.get("sequence_count") != 512
            or u512.get("processed_rows") != 10_240_000
            or u512.get("scored_rows") != 10_189_312):
        raise ValueError("A08 exact U512 binding changed")
    if set(flat).intersection(comparison_ids):
        raise ValueError("A08 training ancestors intersect exact U512")
    counts = [sum(label_map[str(seq)] == q for seq in memberships["base"])
              for q in range(4)]
    if any(count == 0 for count in counts):
        raise ValueError("A08 requires all four Base specialist partitions")
    epoch_memberships = None
    if PROTOCOL_VERSION == "a15":
        epoch_memberships = _a15_epoch_memberships(memberships["base"], label_map, config)
        expected = config["epoch_selection_membership"]
        if (canonical_hash(epoch_memberships["fit"]) != expected["fit_sha256"]
                or canonical_hash(epoch_memberships["validation"]) != expected["validation_sha256"]
                or canonical_hash(epoch_memberships) != expected["joint_sha256"]
                or len(epoch_memberships["fit"]) != 4917
                or len(epoch_memberships["validation"]) != 1227):
            raise ValueError("A15 EpochFit/EpochVal membership binding changed")
    pending = _validate_policy(config, active=False)
    native = _inspect_native_binding(config)
    return {
        "config": config, "memberships": memberships,
        "folds": ordered_folds, "base_class_counts": counts,
        "u512": u512, "data_opened": False,
        "epoch_memberships": epoch_memberships,
        "evidence_exists": _local(config["experiment"]["evidence"]).exists(),
        "active_policy": _local(config["resources"]["active_policy"]),
        "pending_resource": pending,
        "native": native,
    }


def _a15_epoch_memberships(base: list[int], labels: dict, config: dict) -> dict:
    """Deterministic Base-only stratified calibration split; preserve Base order."""
    policy = config["epoch_selection"]
    namespace = policy["membership_namespace"]
    denominator = policy["validation_fraction_denominator"]
    validation = set()
    for q in range(4):
        class_ids = [seq for seq in base if labels[str(seq)] == q]
        count = max(1, len(class_ids) // denominator)
        ranked = sorted(
            class_ids,
            key=lambda seq: (
                hashlib.sha256(f"{namespace}:{seq}".encode("ascii")).digest(), seq
            ),
        )
        validation.update(ranked[:count])
    result = {
        "fit": [seq for seq in base if seq not in validation],
        "validation": [seq for seq in base if seq in validation],
    }
    if (set(result["fit"]).intersection(result["validation"])
            or set(result["fit"] + result["validation"]) != set(base)):
        raise ValueError("invalid A15 EpochFit/EpochVal partition")
    return result


def training_plan() -> dict:
    inspected = inspect_protocol()
    if PROTOCOL_VERSION == "a15":
        labels = _read_json(_local(inspected["config"]["reuse"]["scale_labels"]))["labels"]
        fit_ids = inspected["epoch_memberships"]["fit"]
        validation_ids = inspected["epoch_memberships"]["validation"]
        base = []
        for role in BASE_ROLES:
            wanted = None if role == "G96" else int(role[1]) - 1
            fit_count = sum(wanted is None or labels[str(seq)] == wanted for seq in fit_ids)
            validation_count = sum(
                wanted is None or labels[str(seq)] == wanted for seq in validation_ids
            )
            full_count = 6144 if wanted is None else inspected["base_class_counts"][wanted]
            base.append({
                "stage": "base_selection", "role": role,
                "train_count": fit_count, "validation_count": validation_count,
                "candidate_epochs": list(range(1, 15)),
            })
            base.append({
                "stage": "base_refit", "role": role, "train_count": full_count,
                "epochs": "selected_1_to_14",
            })
    else:
        base = [{"stage": "base", "role": role,
                 "train_count": (6144 if role == "G96" else inspected["base_class_counts"][int(role[1]) - 1])}
                for role in BASE_ROLES]
    oof = [{"stage": "oof", "fold": fold, "variant": variant, "head": head,
            "train_count": 1536, "holdout_count": 512}
           for fold in range(4) for variant in VARIANTS for head in (0, 1)]
    final = [{"stage": "final", "variant": variant, "head": head,
              "train_count": 2048}
             for variant in VARIANTS for head in (0, 1)]
    return {
        "base": base, "meta_generation": list(VARIANTS), "oof": oof,
        "final": final, "lin": list(VARIANTS), "u512": list(VARIANTS),
        "fit_count": len(base) + len(oof) + len(final),
        "negative_meta_does_not_prune": True,
        "native_h96_prerequisite": True,
    }


def _scientific_paths() -> list[Path]:
    config = _config()
    return [
        CONFIG, PLAN, ROOT / "docs/data_contract.md",
        ROOT / "src/alpha_connectome/research_h96.py",
        ROOT / "src/alpha_connectome/research_neural.py",
        ROOT / "src/alpha_connectome/research_residual.py",
        ROOT / "src/alpha_connectome/research_shared.py",
        ROOT / "src/alpha_connectome/research_scale.py",
        ROOT / "src/alpha_connectome/research_scale_experiment.py",
        ROOT / "src/alpha_connectome/research_scale_io.py",
        ROOT / "src/alpha_connectome/research_scale_compare.py",
        ROOT / "src/alpha_connectome/research_parallel.py",
        ROOT / "src/alpha_connectome/research_gru.py",
        ROOT / "src/alpha_connectome/native_gru.cpp",
        ROOT / "scripts/build_research_gru.py",
        ROOT / "src/alpha_connectome/metric.py",
        ROOT / "src/alpha_connectome/features.py",
        ROOT / "scripts/prepare_h96.py",
        ROOT / "tests/test_research_h96.py",
        _local(config["reuse"]["split"]), _local(config["reuse"]["folds"]),
        _local(config["reuse"]["scale_labels"]),
        _local(config["reuse"]["base_scaler"]),
        _local(config["reuse"]["gate_model"]),
        _local(config["comparison"]["config"]),
        _local(config["native"]["library"]),
        _local(config["native"]["build_metadata"]),
        _local(config["native"]["h96_seed17_parity_evidence"]),
    ]


def freeze() -> dict:
    inspected = inspect_protocol()
    _validate_policy(inspected["config"], active=True)
    if inspected["evidence_exists"]:
        raise PermissionError("A08 evidence must not exist before legitimate admission")
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    paths = _scientific_paths()
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"A08 scientific inputs missing: {missing}")
    document = {
        "schema": f"{SCHEMA_STEM}_scientific_freeze_v1",
        "status": "frozen_pending_independent_reviews_and_resource_admission",
        "created_utc": utc_now(),
        "user_command": inspected["config"]["experiment"]["user_command"],
        "experiment_id": EXPERIMENT_ID, "recipe": RECIPE_ID,
        "membership_sha256": MEMBERSHIP_SHA256,
        "folds_sha256": FOLDS_SHA256,
        "comparison_membership_sha256": U512_SHA256,
        "ordered_folds": inspected["folds"],
        "base_class_counts": inspected["base_class_counts"],
        "epoch_selection_memberships": inspected["epoch_memberships"],
        "training_plan": training_plan(),
        "source_sha256": {path.relative_to(ROOT).as_posix(): file_hash(path)
                           for path in paths},
        "native_h96_status": "versioned common native source, build metadata and library frozen",
        "resource_status": (
            "active policy validated at freeze; mutable queue/policy SHA is deliberately "
            f"outside the scientific binding; every stage still requires an atomic {WORKER_ID} lease"
        ),
        "data_opened": False, "fit_run": False, "u512_scored": False,
    }
    document["payload_sha256"] = canonical_hash(document)
    write_json(FREEZE, document, exclusive=True)
    return document


def verify_freeze() -> tuple[dict, dict]:
    inspected = inspect_protocol()
    _validate_policy(inspected["config"], active=True)
    if not FREEZE.is_file():
        raise PermissionError("A08 scientific freeze is missing")
    frozen = _read_json(FREEZE)
    _payload(frozen, "payload_sha256")
    if (frozen.get("schema") != f"{SCHEMA_STEM}_scientific_freeze_v1"
            or frozen.get("experiment_id") != EXPERIMENT_ID
            or frozen.get("recipe") != RECIPE_ID
            or frozen.get("membership_sha256") != MEMBERSHIP_SHA256
            or frozen.get("folds_sha256") != FOLDS_SHA256
            or frozen.get("comparison_membership_sha256") != U512_SHA256
            or frozen.get("ordered_folds") != inspected["folds"]
            or frozen.get("epoch_selection_memberships") != inspected["epoch_memberships"]
            or frozen.get("training_plan") != training_plan()):
        raise ValueError("A08 scientific freeze contract changed")
    mismatches = {
        name: {"parent_sha256": digest, "current_sha256": file_hash(_local(name))}
        for name, digest in frozen.get("source_sha256", {}).items()
        if file_hash(_local(name)) != digest
    }
    if mismatches:
        _verify_a15_r4_source_transfer(mismatches)
    return inspected, frozen


def _verify_a15_r4_source_transfer(mismatches: dict) -> dict:
    if EXPERIMENT_ID != "h96_a15_r4" or not A15_R4_TRANSFER_FREEZE.is_file():
        name = next(iter(mismatches))
        raise ValueError(f"A08 frozen source changed: {name}")
    transfer = _read_json(A15_R4_TRANSFER_FREEZE)
    _payload(transfer, "payload_sha256")
    if (transfer.get("schema") != "h96_a15_r4_source_transfer_freeze_v1"
            or transfer.get("status") != "frozen_pending_reviews_and_authorization"
            or transfer.get("parent_freeze_sha256") != file_hash(FREEZE)
            or transfer.get("parent_authorization_sha256") != file_hash(AUTHORIZATION)
            or transfer.get("scientific_delta") != "zero"
            or transfer.get("changed_sources") != mismatches):
        raise ValueError("A15-r4 source-transfer freeze changed")
    return transfer


def freeze_a15_r4_source_transfer() -> dict:
    """Freeze coordination-only source drift while preserving completed G96."""
    if EXPERIMENT_ID != "h96_a15_r4":
        raise PermissionError("source transfer is only defined for A15-r4")
    if A15_R4_TRANSFER_FREEZE.exists():
        raise FileExistsError(A15_R4_TRANSFER_FREEZE)
    inspected = inspect_protocol()
    _validate_policy(inspected["config"], active=True)
    frozen = _read_json(FREEZE)
    _payload(frozen, "payload_sha256")
    current = {name: file_hash(_local(name))
               for name in frozen.get("source_sha256", {})}
    mismatches = {
        name: {"parent_sha256": digest, "current_sha256": current[name]}
        for name, digest in frozen.get("source_sha256", {}).items()
        if current[name] != digest
    }
    allowed = {
        "src/alpha_connectome/research_h96.py",
        "src/alpha_connectome/research_parallel.py",
    }
    if set(mismatches) != allowed:
        raise ValueError(f"unexpected A15-r4 source-transfer delta: {sorted(mismatches)}")
    marker = EVIDENCE / "base/G96/complete.json"
    complete = _read_json(marker)
    reused = {"base/G96/complete.json": file_hash(marker)}
    for name, digest in complete.get("files_sha256", {}).items():
        path = marker.parent / name
        if file_hash(path) != digest:
            raise ValueError(f"completed G96 artifact changed: {path}")
        reused[f"base/G96/{name}"] = digest
    document = {
        "schema": "h96_a15_r4_source_transfer_freeze_v1",
        "status": "frozen_pending_reviews_and_authorization",
        "created_utc": utc_now(),
        "parent_freeze_sha256": file_hash(FREEZE),
        "parent_authorization_sha256": file_hash(AUTHORIZATION),
        "scope": "Continue exact A15-r4 after coordination-only shared source drift; preserve completed G96 and do not change scientific recipe, memberships, folds, seed, epoch selection or U512 binding.",
        "scientific_delta": "zero",
        "changed_sources": mismatches,
        "current_source_sha256": current,
        "reused_completed_artifacts": reused,
        "next_stage": "base/E1 selection and full-Base refit",
        "data_opened": False, "fit_run": False, "u512_scored": False,
    }
    document["payload_sha256"] = canonical_hash(document)
    write_json(A15_R4_TRANSFER_FREEZE, document, exclusive=True)
    return document


def authorize_a15_r4_source_transfer(user_command: str) -> dict:
    transfer = _verify_a15_r4_source_transfer({
        name: {"parent_sha256": digest, "current_sha256": file_hash(_local(name))}
        for name, digest in _read_json(FREEZE).get("source_sha256", {}).items()
        if file_hash(_local(name)) != digest
    })
    reviews = {}
    for label, path, schema in (
            ("leakage", A15_R4_TRANSFER_LEAKAGE_REVIEW,
             "h96_a15_r4_source_transfer_leakage_review_v1"),
            ("validation", A15_R4_TRANSFER_VALIDATION_REVIEW,
             "h96_a15_r4_source_transfer_validation_review_v1")):
        review = _read_json(path)
        if (review.get("schema") != schema
                or review.get("freeze_sha256") != file_hash(A15_R4_TRANSFER_FREEZE)
                or review.get("verdict") not in ("PASS", "PASS_WITH_RISKS")):
            raise PermissionError("positive A15-r4 source-transfer reviews required")
        reviews[label] = file_hash(path)
    document = {
        "schema": "h96_a15_r4_source_transfer_authorization_v1",
        "status": "authorized", "created_utc": utc_now(),
        "user_command": user_command,
        "freeze_sha256": file_hash(A15_R4_TRANSFER_FREEZE),
        "parent_authorization_sha256": file_hash(AUTHORIZATION),
        "review_sha256": reviews,
        "permissions": {"continue_existing_a15_r4": True, "new_recipe": False,
                        "screen": False, "confirm": False, "submission": False},
    }
    document["payload_sha256"] = canonical_hash(document)
    write_json(A15_R4_TRANSFER_AUTHORIZATION, document, exclusive=True)
    return document


def authorize() -> dict:
    inspected, frozen = verify_freeze()
    if AUTHORIZATION.exists():
        raise FileExistsError(AUTHORIZATION)
    reviews = {}
    for name, path in (("leakage", LEAKAGE_REVIEW), ("validation", VALIDATION_REVIEW)):
        if not path.is_file():
            raise PermissionError(f"A08 {name} review is required")
        review = _read_json(path)
        if review.get("verdict") not in ("PASS", "PASS_WITH_RISKS"):
            raise PermissionError(f"A08 {name} review does not permit authorization")
        if review.get("freeze_sha256") != file_hash(FREEZE):
            raise ValueError(f"A08 {name} review is not bound to this freeze")
        reviews[name] = file_hash(path)
    from .paths import DEFAULT_CONFIG
    from .research_scale_io import source_binding
    document = {
        "schema": f"{SCHEMA_STEM}_authorization_v1", "status": "authorized_waiting_resource_lease",
        "created_utc": utc_now(), "worker_id": WORKER_ID,
        "user_command": frozen["user_command"], "freeze_sha256": file_hash(FREEZE),
        "review_sha256": reviews,
        "scope": [*VARIANTS,
                  ("five_selection_plus_five_full_base_refit_H96"
                   if PROTOCOL_VERSION == "a15" else "five_base_H96"),
                  "16_OOF_R", "4_final_R", "LIN", "native_parity",
                  "exact_U512", "model_results_update"],
        "screen_permission": False, "confirm_permission": False,
        "independent_confirm_permission": False,
        "submission_permission": False, "resource_admission_required": True,
        "run_permission": True, "data_access_permission": True,
        "u512_permission": True, "source_binding": source_binding(),
        "base_meta_membership_sha256": canonical_hash({
            name: list(inspected["memberships"][name]) for name in ("base", "meta")
        }),
        "path_config_sha256": file_hash(DEFAULT_CONFIG),
        "train_path": _configured_train_path(),
    }
    document["payload_sha256"] = canonical_hash(document)
    write_json(AUTHORIZATION, document, exclusive=True)
    return document


def verify_authorization() -> tuple[dict, dict, dict]:
    inspected, frozen = verify_freeze()
    if not AUTHORIZATION.is_file():
        raise PermissionError("A08 authorization is missing")
    authorization = _read_json(AUTHORIZATION)
    _payload(authorization, "payload_sha256")
    from .paths import DEFAULT_CONFIG
    from .research_scale_io import source_binding
    if (authorization.get("schema") != f"{SCHEMA_STEM}_authorization_v1"
            or authorization.get("worker_id") != WORKER_ID
            or authorization.get("freeze_sha256") != file_hash(FREEZE)
            or authorization.get("run_permission") is not True
            or authorization.get("data_access_permission") is not True
            or authorization.get("u512_permission") is not True
            or authorization.get("resource_admission_required") is not True
            or authorization.get("base_meta_membership_sha256") != canonical_hash({
                name: list(inspected["memberships"][name]) for name in ("base", "meta")
            })
            or authorization.get("source_binding") != source_binding()
            or authorization.get("path_config_sha256") != file_hash(DEFAULT_CONFIG)
            or authorization.get("train_path") != _configured_train_path()
            or any(authorization.get(key) is not False for key in
                   ("screen_permission", "confirm_permission",
                    "independent_confirm_permission", "submission_permission"))):
        raise PermissionError("A08 authorization differs from frozen scope")
    parent_sources = frozen.get("source_sha256", {})
    if any(file_hash(_local(name)) != digest for name, digest in parent_sources.items()):
        transfer = _verify_a15_r4_source_transfer({
            name: {"parent_sha256": digest, "current_sha256": file_hash(_local(name))}
            for name, digest in parent_sources.items()
            if file_hash(_local(name)) != digest
        })
        if not A15_R4_TRANSFER_AUTHORIZATION.is_file():
            raise PermissionError("A15-r4 source-transfer authorization is missing")
        continuation = _read_json(A15_R4_TRANSFER_AUTHORIZATION)
        _payload(continuation, "payload_sha256")
        if (continuation.get("schema") != "h96_a15_r4_source_transfer_authorization_v1"
                or continuation.get("status") != "authorized"
                or continuation.get("freeze_sha256") != file_hash(A15_R4_TRANSFER_FREEZE)
                or continuation.get("parent_authorization_sha256") != file_hash(AUTHORIZATION)
                or continuation.get("permissions") != {
                    "continue_existing_a15_r4": True, "new_recipe": False,
                    "screen": False, "confirm": False, "submission": False}):
            raise PermissionError("A15-r4 source-transfer authorization changed")
    return inspected, frozen, authorization


def _fit_directory(role: str) -> Path:
    if role not in BASE_ROLES:
        raise ValueError("unknown A08 base role")
    return EVIDENCE / "base" / role


def _verified_marker(directory: Path, name: str = "complete.json") -> dict | None:
    marker = directory / name
    if not marker.exists():
        return None
    value = _read_json(marker)
    for relative, digest in value.get("files_sha256", {}).items():
        if file_hash(directory / relative) != digest:
            raise ValueError(f"completed A08 artifact changed: {directory / relative}")
    return value


def _pair_file_hashes(directory: Path, prefix: str = "models") -> dict:
    marker = directory / "pair_complete.json"
    complete = _read_json(marker)
    files = {f"{prefix}/{name}": digest
             for name, digest in complete.get("files_sha256", {}).items()}
    files[f"{prefix}/pair_complete.json"] = file_hash(marker)
    for name, digest in complete.get("files_sha256", {}).items():
        if file_hash(directory / name) != digest:
            raise ValueError(f"completed A08 residual artifact changed: {directory / name}")
    return files


def _role_ids(inspected: dict, role: str) -> list[int]:
    base = inspected["memberships"]["base"]
    if role == "G96":
        return list(base)
    labels = _read_json(_local(inspected["config"]["reuse"]["scale_labels"]))["labels"]
    wanted = int(role[1]) - 1
    return [seq for seq in base if int(labels[str(seq)]) == wanted]


def _h96_native_factory():
    """Return the single-core H96 factory once its owner publishes the ABI.

    Keeping the lookup here makes an absent or renamed common interface a hard
    prerequisite, never a reason to introduce a Python production recurrence.
    """
    from . import research_gru
    factory = getattr(research_gru, "make_generic_predictor", None)
    if factory is None:
        raise PermissionError("reviewed common H96 native interface is not available")
    return factory


def _native_library(inspected: dict) -> Path:
    configured = inspected["config"].get("native", {}).get("library")
    if not configured:
        raise PermissionError("versioned common H96 native library is not frozen")
    return _local(configured)


def _verify_native_runtime_source(inspected: dict, parity: dict | None = None) -> None:
    """Reject wrapper drift after the initial protocol/freeze inspection."""
    expected = inspected.get("native", {}).get("python_wrapper_sha256")
    wrapper = ROOT / "src/alpha_connectome/research_gru.py"
    if (not isinstance(expected, str) or len(expected) != 64
            or file_hash(wrapper) != expected):
        raise ValueError("A15 native parity source binding changed")
    if (parity is not None and parity.get("status") == "passed"
            and parity.get("python_source_sha256") != expected):
        raise ValueError("A15 recorded native parity source binding changed")


def _verified_base_marker(role: str, inspected: dict) -> dict | None:
    marker = _verified_marker(_fit_directory(role))
    if marker is None or PROTOCOL_VERSION != "a15":
        return marker
    parity_path = _fit_directory(role) / "native_parity.json"
    if not parity_path.is_file():
        raise FileNotFoundError("A15 completed refit parity evidence is missing")
    parity = _read_json(parity_path)
    if parity.get("status") != "passed":
        raise ValueError("A15 completed refit parity did not pass")
    _verify_native_runtime_source(inspected, parity)
    return marker


def _checkpoint_policy(config: dict) -> dict:
    description = config["neural"]["checkpoint"]
    if description == "fixed final epoch3":
        return {"kind": "fixed_final", "candidate_epochs": [3]}
    expected = "latest epoch in [1,2,3] passing exact native H96 parity"
    policy = config.get("checkpoint_compatibility", {})
    if description != expected:
        if (description == "validation-selected epoch1..14 then fresh full-Base refit"
                and PROTOCOL_VERSION == "a15"):
            return {"kind": "validation_selected", **config["epoch_selection"]}
        raise ValueError("unknown H96 checkpoint policy")
    if policy.get("candidate_epochs") != [1, 2, 3]:
        raise ValueError("A08-v2 requires ordered epoch1..3 candidates")
    return {"kind": "latest_native_compatible", **policy}


def _select_compatible_epoch(parity_by_epoch: dict[int, dict]) -> int:
    if set(parity_by_epoch) != {1, 2, 3}:
        raise ValueError("A08-v2 requires parity evidence for epochs 1, 2 and 3")
    for epoch, parity in parity_by_epoch.items():
        if parity.get("epoch") != epoch or parity.get("status") not in ("passed", "failed"):
            raise ValueError("invalid A08-v2 parity candidate evidence")
    passing = [epoch for epoch in (1, 2, 3)
               if parity_by_epoch[epoch]["status"] == "passed"]
    if not passing:
        raise RuntimeError("no A08-v2 base epoch passed exact native parity")
    return max(passing)


def _candidate_paths(directory: Path, epoch: int) -> tuple[Path, Path, Path]:
    if epoch not in (1, 2, 3):
        raise ValueError("invalid A08-v2 candidate epoch")
    return (directory / f"epoch{epoch}.pt", directory / f"epoch{epoch}.json",
            directory / f"epoch{epoch}.native_parity.json")


def _load_base_candidate(directory: Path, role: str, epoch: int,
                         train_ids) -> tuple[dict, dict, dict | None] | None:
    checkpoint, record_path, parity_path = _candidate_paths(directory, epoch)
    present = (checkpoint.exists(), record_path.exists(), parity_path.exists())
    if not any(present):
        return None
    if not all(present[:2]):
        raise RuntimeError("partial A08-v2 candidate checkpoint/record")
    record = _read_json(record_path)
    digest = file_hash(checkpoint)
    if (record.get("role") != role or record.get("epoch") != epoch
            or record.get("train_ids") != list(train_ids)
            or record.get("checkpoint_sha256") != digest
            or len(record.get("history", ())) != epoch):
        raise ValueError("A08-v2 candidate record changed")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    core = {key: value for key, value in record.items() if key != "checkpoint_sha256"}
    if (saved.get("epoch") != epoch or saved.get("record") != core
            or set(saved.get("model", {})) != set(H96GRU(17).state_dict())):
        raise ValueError("A08-v2 self-describing candidate changed")
    parity = _read_json(parity_path) if parity_path.exists() else None
    if parity is not None and (parity.get("epoch") != epoch
                               or parity.get("checkpoint_sha256") != digest
                               or parity.get("status") not in ("passed", "failed")):
        raise ValueError("A08-v2 candidate parity binding changed")
    return saved, record, parity


def _candidate_parity(model: H96GRU, checkpoint: Path, epoch: int,
                      inspected: dict) -> dict:
    from .research_gru import check_generic_synthetic_parity
    _verify_native_runtime_source(inspected)
    try:
        result = check_generic_synthetic_parity(
            model, library=_native_library(inspected),
            steps=(inspected["config"].get("checkpoint_compatibility")
                   or inspected["config"]["epoch_selection"])["parity_steps"],
        )
        status, failure = "passed", None
    except AssertionError as error:
        result, status, failure = {}, "failed", str(error)
    parity = {
        "status": status, "epoch": epoch,
        "checkpoint_sha256": file_hash(checkpoint),
        "selection_uses_quality_metric": PROTOCOL_VERSION == "a15",
        "failure": failure,
        **result,
    }
    _verify_native_runtime_source(inspected, parity)
    return parity


def _fit_base_native_compatible(view, directory: Path, role: str,
                                admission, inspected: dict) -> dict:
    """A08-v2: train fixed epochs and select only by frozen native validity."""
    if complete := _verified_marker(directory):
        return complete
    from .research_neural import configure_runtime, epoch_order, state_sha256, train_epoch
    configure_runtime("cuda")
    directory.mkdir(parents=True, exist_ok=True)
    loaded = []
    missing_seen = False
    for epoch in (1, 2, 3):
        candidate = _load_base_candidate(directory, role, epoch, view.ids)
        if candidate is None:
            missing_seen = True
        elif missing_seen:
            raise ValueError("A08-v2 candidate epochs are not contiguous")
        else:
            loaded.append(candidate)
    for saved, record, parity in loaded:
        if parity is not None:
            continue
        epoch = record["epoch"]
        checkpoint, _record_path, parity_path = _candidate_paths(directory, epoch)
        cpu_model = H96GRU(17)
        cpu_model.load_state_dict(saved["model"], strict=True)
        parity = _candidate_parity(cpu_model.eval(), checkpoint, epoch, inspected)
        write_json(parity_path, parity, exclusive=True)
    if loaded:
        saved, record, _parity = loaded[-1]
        model = H96GRU(17)
        model.load_state_dict(saved["model"], strict=True)
        initial = record["initial_state_sha256"]
        history = list(record["history"])
        start_epoch = record["epoch"] + 1
        model.to("cuda")
        optimizer = make_optimizer(model, {
            "learning_rate": .001, "betas": [.9, .999], "epsilon": 1e-8,
            "weight_decay": .0001, "amsgrad": False,
            "foreach": False, "fused": False,
        })
        optimizer.load_state_dict(saved["optimizer"])
    else:
        model, _ = initialized_model()
        initial = state_sha256(model)
        history, start_epoch = [], 1
        model.to("cuda")
        optimizer = make_optimizer(model, {
            "learning_rate": .001, "betas": [.9, .999], "epsilon": 1e-8,
            "weight_decay": .0001, "amsgrad": False,
            "foreach": False, "fused": False,
        })
        if optimizer.state:
            raise ValueError("A08-v2 optimizer must start empty")

    def pre_step(_optimizer, _args, _kwargs):
        admission.check()
        return None

    optimizer.register_step_pre_hook(pre_step)
    for epoch in range(start_epoch, 4):
        admission.check()
        order = epoch_order(view.ids, epoch, 17)
        history.append({
            "epoch": epoch, "order_sha256": canonical_hash(order),
            **train_epoch(view, model, optimizer, order, device="cuda"),
        })
        core = {
            "role": role, "seed": 17, "epoch": epoch,
            "train_ids": list(view.ids), "initial_state_sha256": initial,
            "fresh_optimizer_initial_state_entries": 0,
            "final_state_sha256": state_sha256(model),
            "history": list(history),
        }
        checkpoint, record_path, parity_path = _candidate_paths(directory, epoch)
        with checkpoint.open("xb") as stream:
            torch.save({
                "model": {name: value.detach().cpu()
                          for name, value in model.state_dict().items()},
                "optimizer": optimizer.state_dict(), "epoch": epoch,
                "record": core,
            }, stream)
        record = {**core, "checkpoint_sha256": file_hash(checkpoint)}
        write_json(record_path, record, exclusive=True)
        cpu_model = H96GRU(17)
        cpu_model.load_state_dict(torch.load(
            checkpoint, map_location="cpu", weights_only=True
        )["model"], strict=True)
        parity = _candidate_parity(cpu_model.eval(), checkpoint, epoch, inspected)
        write_json(parity_path, parity, exclusive=True)
        admission.check()

    candidates = {
        epoch: _load_base_candidate(directory, role, epoch, view.ids)
        for epoch in (1, 2, 3)
    }
    parity_by_epoch = {epoch: candidates[epoch][2] for epoch in (1, 2, 3)}
    try:
        selected_epoch = _select_compatible_epoch(parity_by_epoch)
    except RuntimeError:
        failure = {
            "status": "blocked_no_native_compatible_epoch", "role": role,
            "candidate_checkpoint_sha256": {
                str(epoch): candidates[epoch][1]["checkpoint_sha256"]
                for epoch in (1, 2, 3)
            },
            "parity_sha256": {
                str(epoch): file_hash(_candidate_paths(directory, epoch)[2])
                for epoch in (1, 2, 3)
            },
        }
        _write_or_verify_json(
            directory / "compatibility_failure.json", failure,
            "A08-v2 compatibility failure evidence changed",
        )
        raise

    selected_checkpoint, selected_record_path, selected_parity_path = _candidate_paths(
        directory, selected_epoch
    )
    checkpoint, record_path = directory / "model.pt", directory / "fit.json"
    if checkpoint.exists():
        if file_hash(checkpoint) != file_hash(selected_checkpoint):
            raise ValueError("A08-v2 selected checkpoint changed")
    else:
        shutil.copyfile(selected_checkpoint, checkpoint)
    selected_record = _read_json(selected_record_path)
    final_record = {
        **selected_record,
        "selected_epoch": selected_epoch,
        "checkpoint_policy": "latest_native_compatible_epoch",
        "candidate_epochs": [1, 2, 3],
        "checkpoint_sha256": file_hash(checkpoint),
    }
    _write_or_verify_json(record_path, final_record, "A08-v2 selected record changed")
    selected_parity = _read_json(selected_parity_path)
    selected_parity["checkpoint_sha256"] = file_hash(checkpoint)
    _write_or_verify_json(
        directory / "native_parity.json", selected_parity,
        "A08-v2 selected native parity changed",
    )
    files = {name: file_hash(directory / name)
             for name in ("model.pt", "fit.json", "native_parity.json")}
    for epoch in (1, 2, 3):
        for path in _candidate_paths(directory, epoch):
            files[path.name] = file_hash(path)
    marker = {
        "status": "complete", "role": role,
        "selected_epoch": selected_epoch,
        "checkpoint_sha256": files["model.pt"], "files_sha256": files,
    }
    write_json(directory / "complete.json", marker, exclusive=True)
    return marker


def _a15_candidate_paths(directory: Path, epoch: int) -> tuple[Path, Path, Path, Path, Path]:
    if epoch not in range(1, 15):
        raise ValueError("A15 candidate epoch must be in 1..14")
    stem = directory / f"epoch{epoch}"
    return (
        stem.with_suffix(".pt"), stem.with_suffix(".json"),
        directory / f"epoch{epoch}.native_parity.json",
        directory / f"epoch{epoch}.validation.npz",
        directory / f"epoch{epoch}.validation.json",
    )


def _admission_step_hook(admission):
    """PyTorch optimizer pre-hook: check the lease without returning telemetry."""
    def pre_step(_optimizer, _args, _kwargs):
        admission.check()
        return None
    return pre_step


def _evaluate_a15_candidate(validation_view, model: H96GRU, directory: Path,
                            epoch: int, inspected: dict, admission) -> dict:
    """Evaluate one parity-valid checkpoint on the Base-only EpochVal split."""
    checkpoint, record_path, parity_path, moments_path, metrics_path = _a15_candidate_paths(
        directory, epoch
    )
    if metrics_path.exists():
        result, _moments = _verify_a15_validation_evidence(
            directory, epoch, validation_view.ids
        )
        return result
    parity = _read_json(parity_path)
    if (parity.get("status") != "passed"
            or parity.get("checkpoint_sha256") != file_hash(checkpoint)):
        raise ValueError("A15 validation requires checkpoint-bound passing parity")
    from .metric import GlobalWeightedPearson
    from .research import MOMENT_NAMES
    overall = GlobalWeightedPearson()
    moments, rows = [], []
    predictor = _h96_native_factory()(
        model.eval(), library=_native_library(inspected), parity_steps=20_000
    )
    try:
        for seq in validation_view.ids:
            admission.check()
            values, targets, mask = validation_view.get(seq)
            prediction = np.asarray(predictor(values), dtype=np.float32)
            if prediction.shape != targets.shape or not np.isfinite(prediction).all():
                raise ValueError("invalid A15 EpochVal prediction")
            overall.update(targets, prediction, mask)
            packed, count = _sequence_moments(targets, prediction, mask)
            moments.append(packed); rows.append(count)
    finally:
        predictor.close()
    score = overall.result()
    if score["undefined_targets"]:
        raise ValueError("A15 EpochVal metric is undefined")
    with moments_path.open("xb") as stream:
        np.savez(
            stream, seq_ix=np.asarray(validation_view.ids, np.int64),
            moments=np.stack(moments), rows=np.asarray(rows, np.int64),
            names=np.asarray(MOMENT_NAMES),
        )
    packed_moments = np.stack(moments)
    packed_rows = np.asarray(rows, np.int64)
    reproduced = _metric_from_moments(packed_moments, packed_rows)
    if any(abs(score[key] - reproduced[key]) > 1e-12
           for key in ("wp_t0", "wp_t1", "wp")):
        raise ValueError("A15 EpochVal moments do not reproduce the pooled score")
    result = {
        "status": "complete", "epoch": epoch,
        "seq_ix": list(validation_view.ids), **score,
        "validation_membership_sha256": canonical_hash(list(validation_view.ids)),
        "checkpoint_sha256": file_hash(checkpoint),
        "candidate_record_sha256": file_hash(record_path),
        "native_parity_sha256": file_hash(parity_path),
        "moments_sha256": file_hash(moments_path),
    }
    write_json(metrics_path, result, exclusive=True)
    return _verify_a15_validation_evidence(directory, epoch, validation_view.ids)[0]


def _verify_a15_validation_evidence(directory: Path, epoch: int,
                                    validation_ids) -> tuple[dict, np.ndarray]:
    """Bind EpochVal score/moments to the exact candidate and passing parity."""
    from .research import MOMENT_NAMES
    checkpoint, record_path, parity_path, moments_path, metrics_path = (
        _a15_candidate_paths(directory, epoch)
    )
    if not all(path.is_file() for path in (
            checkpoint, record_path, parity_path, moments_path, metrics_path)):
        raise FileNotFoundError("incomplete A15 candidate validation evidence")
    result, parity = _read_json(metrics_path), _read_json(parity_path)
    ids = list(validation_ids)
    if (result.get("status") != "complete" or result.get("epoch") != epoch
            or result.get("seq_ix") != ids
            or result.get("validation_membership_sha256") != canonical_hash(ids)
            or result.get("checkpoint_sha256") != file_hash(checkpoint)
            or result.get("candidate_record_sha256") != file_hash(record_path)
            or result.get("native_parity_sha256") != file_hash(parity_path)
            or result.get("moments_sha256") != file_hash(moments_path)
            or parity.get("status") != "passed"
            or parity.get("checkpoint_sha256") != file_hash(checkpoint)):
        raise ValueError("A15 candidate validation provenance changed")
    with np.load(moments_path, allow_pickle=False) as arrays:
        if (set(arrays.files) != {"seq_ix", "moments", "rows", "names"}
                or not np.array_equal(arrays["seq_ix"], np.asarray(ids, np.int64))
                or list(arrays["names"]) != list(MOMENT_NAMES)):
            raise ValueError("A15 EpochVal moments schema/order changed")
        moments, rows = arrays["moments"].copy(), arrays["rows"].copy()
    if (moments.shape != (len(ids), len(MOMENT_NAMES), 2)
            or rows.shape != (len(ids),) or np.any(rows != 19_901)):
        raise ValueError("A15 EpochVal moments coverage changed")
    reproduced = _metric_from_moments(moments, rows)
    if (result.get("rows") != reproduced["rows"]
            or result.get("undefined_targets") != []
            or any(abs(result.get(key, np.nan) - reproduced[key]) > 1e-12
                   for key in ("wp_t0", "wp_t1", "wp"))):
        raise ValueError("A15 EpochVal score is not reproduced by frozen moments")
    return result, moments


def _select_a15_epoch(directory: Path, role: str, validation_ids: tuple[int, ...],
                      inspected: dict) -> dict:
    """Paired whole-sequence one-SE selection among native-valid epochs."""
    selection_path = directory / "selection.json"
    from .research import bootstrap_scores
    candidates, moments, evidence = {}, {}, {}
    for epoch in range(1, 15):
        checkpoint, record_path, parity_path, moments_path, metrics_path = (
            _a15_candidate_paths(directory, epoch)
        )
        parity = _read_json(parity_path)
        if parity.get("status") != "passed":
            continue
        metrics, moments[epoch] = _verify_a15_validation_evidence(
            directory, epoch, validation_ids
        )
        candidates[epoch] = metrics
        evidence[str(epoch)] = {
            "checkpoint_sha256": file_hash(checkpoint),
            "candidate_record_sha256": file_hash(record_path),
            "native_parity_sha256": file_hash(parity_path),
            "validation_moments_sha256": file_hash(moments_path),
            "validation_metrics_sha256": file_hash(metrics_path),
        }
    if not candidates:
        raise RuntimeError("no A15 epoch passed native parity")
    raw_best = min(candidates, key=lambda epoch: (-candidates[epoch]["wp"], epoch))
    policy = inspected["config"]["epoch_selection"]
    indices = np.random.default_rng(policy["bootstrap_seed"]).integers(
        0, len(validation_ids),
        size=(policy["bootstrap_repetitions"], len(validation_ids)),
    )
    best_boot = bootstrap_scores(moments[raw_best], indices)
    diagnostics, eligible = {}, []
    for epoch in sorted(candidates):
        candidate_boot = bootstrap_scores(moments[epoch], indices)
        difference = best_boot - candidate_boot
        se_targets = difference.std(axis=0, ddof=1)
        se_mean = difference.mean(axis=1).std(ddof=1)
        gaps = np.asarray([
            candidates[raw_best]["wp_t0"] - candidates[epoch]["wp_t0"],
            candidates[raw_best]["wp_t1"] - candidates[epoch]["wp_t1"],
        ])
        gap_mean = candidates[raw_best]["wp"] - candidates[epoch]["wp"]
        within = bool(
            np.all(gaps <= se_targets + 1e-15) and gap_mean <= se_mean + 1e-15
        )
        if within:
            eligible.append(epoch)
        diagnostics[str(epoch)] = {
            "score": {key: candidates[epoch][key] for key in ("wp_t0", "wp_t1", "wp")},
            "gap_to_raw_best_t0_t1": gaps.tolist(),
            "gap_to_raw_best_mean": float(gap_mean),
            "paired_se_t0_t1": se_targets.tolist(),
            "paired_se_mean": float(se_mean),
            "eligible": within,
        }
    selected_epoch = min(eligible)
    result = {
        "status": "selected", "role": role, "raw_best_epoch": raw_best,
        "selected_epoch": selected_epoch, "eligible_epochs": eligible,
        "candidate_epochs": list(range(1, 15)),
        "selection_rule": policy["selection_rule"],
        "selection_policy_sha256": canonical_hash(policy),
        "bootstrap_repetitions": policy["bootstrap_repetitions"],
        "bootstrap_seed": policy["bootstrap_seed"],
        "validation_ids": list(validation_ids),
        "validation_membership_sha256": canonical_hash(list(validation_ids)),
        "candidate_evidence_sha256": evidence,
        "diagnostics": diagnostics,
    }
    _write_or_verify_json(
        selection_path, result, "A15 epoch selection evidence changed"
    )
    return result


def _fit_a15_selection(fit_view, validation_view, directory: Path, role: str,
                       admission, inspected: dict) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    _verify_native_runtime_source(inspected)
    from .research_neural import configure_runtime, epoch_order, state_sha256, train_epoch
    configure_runtime("cuda")
    loaded = []
    missing_seen = False
    for epoch in range(1, 15):
        checkpoint, record_path, parity_path, _moments, _metrics = _a15_candidate_paths(
            directory, epoch
        )
        present = checkpoint.exists(), record_path.exists(), parity_path.exists()
        if not any(present):
            missing_seen = True
            continue
        if not all(present):
            raise RuntimeError("partial A15 selection checkpoint")
        if missing_seen:
            raise ValueError("A15 selection checkpoints are not contiguous")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        record = _read_json(record_path)
        parity = _read_json(parity_path)
        _verify_native_runtime_source(inspected, parity)
        if (record.get("role") != role or record.get("epoch") != epoch
                or record.get("train_ids") != list(fit_view.ids)
                or record.get("checkpoint_sha256") != file_hash(checkpoint)
                or saved.get("record") != {k: v for k, v in record.items()
                                              if k != "checkpoint_sha256"}
                or parity.get("checkpoint_sha256") != file_hash(checkpoint)):
            raise ValueError("A15 selection checkpoint binding changed")
        loaded.append((saved, record, parity))
    if loaded:
        saved, record, _parity = loaded[-1]
        model = H96GRU(17); model.load_state_dict(saved["model"], strict=True)
        initial = record["initial_state_sha256"]
        history = list(record["history"]); start_epoch = record["epoch"] + 1
        model.to("cuda")
        optimizer = make_optimizer(model, {
            "learning_rate": .001, "betas": [.9, .999], "epsilon": 1e-8,
            "weight_decay": .0001, "amsgrad": False, "foreach": False, "fused": False,
        })
        optimizer.load_state_dict(saved["optimizer"])
    else:
        model, _ = initialized_model(); initial = state_sha256(model)
        history, start_epoch = [], 1; model.to("cuda")
        optimizer = make_optimizer(model, {
            "learning_rate": .001, "betas": [.9, .999], "epsilon": 1e-8,
            "weight_decay": .0001, "amsgrad": False, "foreach": False, "fused": False,
        })
        if optimizer.state:
            raise ValueError("A15 selection optimizer must start empty")
    optimizer.register_step_pre_hook(_admission_step_hook(admission))
    for epoch in range(start_epoch, 15):
        admission.check()
        order = epoch_order(fit_view.ids, epoch, 17)
        history.append({
            "epoch": epoch, "order_sha256": canonical_hash(order),
            **train_epoch(fit_view, model, optimizer, order, device="cuda"),
        })
        core = {
            "role": role, "seed": 17, "epoch": epoch,
            "train_ids": list(fit_view.ids), "initial_state_sha256": initial,
            "fresh_optimizer_initial_state_entries": 0,
            "final_state_sha256": state_sha256(model), "history": list(history),
        }
        checkpoint, record_path, parity_path, _moments, _metrics = (
            _a15_candidate_paths(directory, epoch)
        )
        with checkpoint.open("xb") as stream:
            torch.save({
                "model": {name: value.detach().cpu()
                          for name, value in model.state_dict().items()},
                "optimizer": optimizer.state_dict(), "epoch": epoch, "record": core,
            }, stream)
        write_json(record_path, {**core, "checkpoint_sha256": file_hash(checkpoint)},
                   exclusive=True)
        cpu_model = H96GRU(17)
        cpu_model.load_state_dict(torch.load(
            checkpoint, map_location="cpu", weights_only=True
        )["model"], strict=True)
        parity = _candidate_parity(cpu_model.eval(), checkpoint, epoch, inspected)
        write_json(parity_path, parity, exclusive=True)
        if parity["status"] == "passed":
            _evaluate_a15_candidate(
                validation_view, cpu_model, directory, epoch, inspected, admission
            )
    # Resume can leave parity-valid checkpoints without their validation record.
    for epoch in range(1, 15):
        checkpoint, _record, parity_path, _moments, metrics_path = _a15_candidate_paths(
            directory, epoch
        )
        parity = _read_json(parity_path)
        if parity["status"] == "passed" and not metrics_path.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            cpu_model = H96GRU(17); cpu_model.load_state_dict(saved["model"], strict=True)
            _evaluate_a15_candidate(
                validation_view, cpu_model, directory, epoch, inspected, admission
            )
    return _select_a15_epoch(directory, role, validation_view.ids, inspected)


def _fit_a15_refit(view, directory: Path, role: str, selection_path: Path,
                    admission, inspected: dict) -> dict:
    """Fresh full-Base refit; selection weights and optimizer are never reused."""
    selection_path = Path(selection_path)
    selection = _read_json(selection_path)
    selected_epoch = selection.get("selected_epoch")
    selection_sha256 = file_hash(selection_path)
    if (selection.get("status") != "selected" or selection.get("role") != role
            or type(selected_epoch) is not int or selected_epoch not in range(1, 15)
            or selection.get("candidate_epochs") != list(range(1, 15))):
        raise ValueError("invalid A15 selection evidence for full-Base refit")
    if complete := _verified_marker(directory):
        if (complete.get("selected_epoch") != selected_epoch
                or complete.get("selection_sha256") != selection_sha256):
            raise ValueError("A15 completed refit selected epoch changed")
        parity_path = directory / "native_parity.json"
        if not parity_path.is_file():
            raise FileNotFoundError("A15 completed refit parity evidence is missing")
        _verify_native_runtime_source(inspected, _read_json(parity_path))
        return complete
    _verify_native_runtime_source(inspected)
    directory.mkdir(parents=True, exist_ok=True)
    from .research_neural import configure_runtime, epoch_order, state_sha256, train_epoch
    configure_runtime("cuda")
    loaded = []
    missing_seen = False
    for epoch in range(1, selected_epoch + 1):
        epoch_checkpoint = directory / f"refit_epoch{epoch}.pt"
        epoch_record = directory / f"refit_epoch{epoch}.json"
        if not epoch_checkpoint.exists() and not epoch_record.exists():
            missing_seen = True
            continue
        if not epoch_checkpoint.exists() or not epoch_record.exists() or missing_seen:
            raise RuntimeError("partial/noncontiguous A15 refit checkpoint evidence")
        saved = torch.load(epoch_checkpoint, map_location="cpu", weights_only=True)
        record = _read_json(epoch_record)
        if (record.get("role") != role or record.get("epoch") != epoch
                or record.get("selected_epoch") != selected_epoch
                or record.get("selection_sha256") != selection_sha256
                or record.get("train_ids") != list(view.ids)
                or record.get("checkpoint_sha256") != file_hash(epoch_checkpoint)
                or saved.get("record") != {k: v for k, v in record.items()
                                              if k != "checkpoint_sha256"}):
            raise ValueError("A15 refit checkpoint binding changed")
        loaded.append((saved, record))
    if loaded:
        saved, record = loaded[-1]
        model = H96GRU(17); model.load_state_dict(saved["model"], strict=True)
        initial = record["initial_state_sha256"]
        history = list(record["history"]); start_epoch = record["epoch"] + 1
        model.to("cuda")
        optimizer = make_optimizer(model, {
            "learning_rate": .001, "betas": [.9, .999], "epsilon": 1e-8,
            "weight_decay": .0001, "amsgrad": False, "foreach": False, "fused": False,
        })
        optimizer.load_state_dict(saved["optimizer"])
    else:
        model, _ = initialized_model(); initial = state_sha256(model); model.to("cuda")
        history, start_epoch = [], 1
        optimizer = make_optimizer(model, {
            "learning_rate": .001, "betas": [.9, .999], "epsilon": 1e-8,
            "weight_decay": .0001, "amsgrad": False, "foreach": False, "fused": False,
        })
        if optimizer.state:
            raise ValueError("A15 refit optimizer must start empty")
    optimizer.register_step_pre_hook(_admission_step_hook(admission))
    for epoch in range(start_epoch, selected_epoch + 1):
        order = epoch_order(view.ids, epoch, 17)
        history.append({
            "epoch": epoch, "order_sha256": canonical_hash(order),
            **train_epoch(view, model, optimizer, order, device="cuda"),
        })
        core = {
            "role": role, "seed": 17, "epoch": epoch,
            "selected_epoch": selected_epoch, "train_ids": list(view.ids),
            "selection_sha256": selection_sha256,
            "initial_state_sha256": initial, "fresh_optimizer_initial_state_entries": 0,
            "final_state_sha256": state_sha256(model), "history": list(history),
            "checkpoint_policy": "A15 Base-only validation selection then fresh full-Base refit",
        }
        epoch_checkpoint = directory / f"refit_epoch{epoch}.pt"
        epoch_record = directory / f"refit_epoch{epoch}.json"
        with epoch_checkpoint.open("xb") as stream:
            torch.save({
                "model": {name: value.detach().cpu()
                          for name, value in model.state_dict().items()},
                "optimizer": optimizer.state_dict(), "epoch": epoch, "record": core,
            }, stream)
        write_json(epoch_record, {**core, "checkpoint_sha256": file_hash(epoch_checkpoint)},
                   exclusive=True)
    source = directory / f"refit_epoch{selected_epoch}.pt"
    source_record = _read_json(directory / f"refit_epoch{selected_epoch}.json")
    checkpoint, record_path = directory / "model.pt", directory / "fit.json"
    if checkpoint.exists():
        if file_hash(checkpoint) != file_hash(source):
            raise ValueError("A15 selected refit checkpoint changed")
    else:
        shutil.copyfile(source, checkpoint)
    final_record = {**source_record, "checkpoint_sha256": file_hash(checkpoint)}
    _write_or_verify_json(record_path, final_record, "A15 final refit record changed")
    cpu_model = H96GRU(17)
    cpu_model.load_state_dict(torch.load(
        checkpoint, map_location="cpu", weights_only=True
    )["model"], strict=True)
    parity_path = directory / "native_parity.json"
    if parity_path.exists():
        parity = _read_json(parity_path)
        _verify_native_runtime_source(inspected, parity)
        if parity.get("checkpoint_sha256") != file_hash(checkpoint):
            raise ValueError("A15 refit parity binding changed")
    else:
        parity = _candidate_parity(cpu_model.eval(), checkpoint, selected_epoch, inspected)
        write_json(parity_path, parity, exclusive=True)
    if parity["status"] != "passed":
        raise RuntimeError("A15 selected full-Base refit failed native parity")
    _verify_native_runtime_source(inspected, parity)
    files = {name: file_hash(directory / name)
             for name in ("model.pt", "fit.json", "native_parity.json")}
    marker = {
        "status": "complete", "role": role, "selected_epoch": selected_epoch,
        "selection_sha256": selection_sha256,
        "checkpoint_sha256": files["model.pt"], "files_sha256": files,
    }
    for epoch in range(1, selected_epoch + 1):
        files[f"refit_epoch{epoch}.pt"] = file_hash(directory / f"refit_epoch{epoch}.pt")
        files[f"refit_epoch{epoch}.json"] = file_hash(directory / f"refit_epoch{epoch}.json")
    write_json(directory / "complete.json", marker, exclusive=True)
    return marker


def _fit_base(view, directory: Path, role: str, admission, inspected: dict) -> dict:
    if _checkpoint_policy(inspected["config"])["kind"] == "latest_native_compatible":
        return _fit_base_native_compatible(view, directory, role, admission, inspected)
    if complete := _verified_marker(directory):
        return complete
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint, record_path = directory / "model.pt", directory / "fit.json"
    if record_path.exists() and not checkpoint.exists():
        raise RuntimeError("A08 base record exists without checkpoint")
    if checkpoint.exists() and not record_path.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        record = saved.get("record")
        if (not isinstance(record, dict) or record.get("role") != role
                or record.get("epoch") != 3 or record.get("train_ids") != list(view.ids)):
            raise RuntimeError("partial A08 base checkpoint is not self-describing")
        write_json(record_path, {**record, "checkpoint_sha256": file_hash(checkpoint)},
                   exclusive=True)
    if not checkpoint.exists():
        from .research_neural import configure_runtime, epoch_order, state_sha256, train_epoch
        configure_runtime("cuda")
        model, optimizer = initialized_model()
        initial = state_sha256(model)
        model.to("cuda")
        # Optimizer is intentionally recreated after device transfer and starts fresh.
        optimizer = make_optimizer(model, {
            "learning_rate": .001, "betas": [.9, .999], "epsilon": 1e-8,
            "weight_decay": .0001, "amsgrad": False,
            "foreach": False, "fused": False,
        })
        if optimizer.state:
            raise ValueError("A08 optimizer must start empty")
        def pre_step(_optimizer, _args, _kwargs):
            admission.check()
            return None
        optimizer.register_step_pre_hook(pre_step)
        history = []
        for epoch in range(1, 4):
            admission.check()
            order = epoch_order(view.ids, epoch, 17)
            history.append({
                "epoch": epoch, "order_sha256": canonical_hash(order),
                **train_epoch(view, model, optimizer, order, device="cuda"),
            })
        record = {
            "role": role, "seed": 17, "epoch": 3,
            "train_ids": list(view.ids), "initial_state_sha256": initial,
            "fresh_optimizer_initial_state_entries": 0,
            "final_state_sha256": state_sha256(model), "history": history,
        }
        with checkpoint.open("xb") as stream:
            torch.save({
                "model": {name: value.detach().cpu()
                          for name, value in model.state_dict().items()},
                "optimizer": optimizer.state_dict(), "epoch": 3,
                "record": record,
            }, stream)
        write_json(record_path, {**record, "checkpoint_sha256": file_hash(checkpoint)},
                   exclusive=True)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = H96GRU(17)
    model.load_state_dict(saved["model"], strict=True)
    parity_path = directory / "native_parity.json"
    if parity_path.exists():
        parity = _read_json(parity_path)
        if parity.get("checkpoint_sha256") != file_hash(checkpoint):
            raise ValueError("A08 native parity/checkpoint binding changed")
    else:
        factory = _h96_native_factory()
        predictor = factory(model, library=_native_library(inspected), parity_steps=20_000)
        try:
            parity = dict(predictor.parity)
        finally:
            predictor.close()
        parity["checkpoint_sha256"] = file_hash(checkpoint)
        write_json(parity_path, parity, exclusive=True)
    files = {name: file_hash(directory / name)
             for name in ("model.pt", "fit.json", "native_parity.json")}
    marker = {"status": "complete", "role": role,
              "checkpoint_sha256": files["model.pt"], "files_sha256": files}
    write_json(directory / "complete.json", marker, exclusive=True)
    return marker


def _load_base_model(role: str, inspected: dict) -> H96GRU:
    directory = _fit_directory(role)
    if _verified_base_marker(role, inspected) is None:
        raise PermissionError(f"A08 base checkpoint incomplete: {role}")
    saved = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    model = H96GRU(17)
    model.load_state_dict(saved["model"], strict=True)
    return model.eval()


def _load_base_native(stack: ExitStack, role: str, inspected: dict):
    predictor = _h96_native_factory()(
        _load_base_model(role, inspected),
        library=_native_library(inspected), parity_steps=20_000
    )
    stack.callback(predictor.close)
    return predictor


def _load_gate(inspected: dict):
    from .research_scale import ScaleGate
    with np.load(_local(inspected["config"]["reuse"]["gate_model"]),
                 allow_pickle=False) as arrays:
        if set(arrays.files) != {"mean", "scale", "coefficients", "intercept"}:
            raise ValueError("unexpected frozen A08 scale gate inventory")
        return ScaleGate(*(arrays[name].copy() for name in
                           ("mean", "scale", "coefficients", "intercept")))


class _AuthorizedReaderAdmission:
    """Expose scientific admission while preserving the resource lease guard."""

    authorized = True

    def __init__(self, resource_lease):
        self._resource_lease = resource_lease

    def check(self, *args, **kwargs):
        return self._resource_lease.check(*args, **kwargs)


def _open_reader(inspected: dict, authorization: dict, admission):
    from .research_scale_io import BaseMetaReader
    memberships = {name: list(inspected["memberships"][name])
                   for name in ("base", "meta")}
    return BaseMetaReader(
        memberships, authorization, _AuthorizedReaderAdmission(admission),
    )


def _a15_preprocessing(reader, inspected: dict, admission) -> tuple[tuple, np.ndarray]:
    """Fit selection-only scaler/target weights on EpochFit, never EpochVal."""
    directory = EVIDENCE / "epoch_selection"
    arrays_path, record_path = directory / "preprocessing.npz", directory / "preprocessing.json"
    fit_ids = inspected["epoch_memberships"]["fit"]
    if arrays_path.exists() or record_path.exists():
        if not arrays_path.exists() or not record_path.exists():
            raise RuntimeError("partial A15 selection preprocessing evidence")
        record = _read_json(record_path)
        if (record.get("fit_ids") != fit_ids
                or record.get("arrays_sha256") != file_hash(arrays_path)):
            raise ValueError("A15 selection preprocessing binding changed")
        with np.load(arrays_path, allow_pickle=False) as arrays:
            return ((arrays["mean"].copy(), arrays["scale"].copy()),
                    arrays["weight_mean"].copy())
    from .research_scale_experiment import SequenceView, fit_base_scaler
    raw_fit = SequenceView(reader, fit_ids, check=admission.check)
    scaler, weight_mean = fit_base_scaler(raw_fit)
    directory.mkdir(parents=True, exist_ok=True)
    with arrays_path.open("xb") as stream:
        np.savez(stream, mean=scaler[0], scale=scaler[1], weight_mean=weight_mean)
    write_json(record_path, {
        "status": "complete", "fit_ids": fit_ids,
        "fit_membership_sha256": canonical_hash(fit_ids),
        "arrays_sha256": file_hash(arrays_path),
        "epoch_validation_targets_used": False,
    }, exclusive=True)
    return scaler, weight_mean


def run_next_base(admission) -> dict:
    inspected, _frozen, authorization = verify_authorization()
    task = next((role for role in BASE_ROLES
                 if _verified_base_marker(role, inspected) is None), None)
    if task is None:
        return {"status": "base_complete", "process_must_exit": True}
    from .research_scale_experiment import SequenceView
    reader = _open_reader(inspected, authorization, admission)
    try:
        ids = _role_ids(inspected, task)
        with np.load(_local(inspected["config"]["reuse"]["base_scaler"]),
                     allow_pickle=False) as arrays:
            full_scaler = (arrays["mean"].copy(), arrays["scale"].copy())
            full_weight_mean = arrays["weight_mean"].copy()
        if PROTOCOL_VERSION == "a15":
            labels = _read_json(_local(
                inspected["config"]["reuse"]["scale_labels"]
            ))["labels"]
            wanted = None if task == "G96" else int(task[1]) - 1
            fit_ids = [seq for seq in inspected["epoch_memberships"]["fit"]
                       if wanted is None or labels[str(seq)] == wanted]
            validation_ids = [seq for seq in inspected["epoch_memberships"]["validation"]
                              if wanted is None or labels[str(seq)] == wanted]
            selection_scaler, selection_weight_mean = _a15_preprocessing(
                reader, inspected, admission
            )
            fit_view = SequenceView(
                reader, fit_ids, scaler=selection_scaler,
                weight_mean=selection_weight_mean, check=admission.check,
            )
            validation_view = SequenceView(
                reader, validation_ids, scaler=selection_scaler,
                weight_mean=selection_weight_mean, check=admission.check,
            )
            selection = _fit_a15_selection(
                fit_view, validation_view, EVIDENCE / "base_selection" / task,
                task, admission, inspected,
            )
            full_view = SequenceView(
                reader, ids, scaler=full_scaler, weight_mean=full_weight_mean,
                check=admission.check,
            )
            result = _fit_a15_refit(
                full_view, _fit_directory(task), task,
                EVIDENCE / "base_selection" / task / "selection.json",
                admission, inspected,
            )
        else:
            view = SequenceView(
                reader, ids, scaler=full_scaler, weight_mean=full_weight_mean,
                check=admission.check,
            )
            result = _fit_base(view, _fit_directory(task), task, admission, inspected)
    finally:
        reader.close()
    return {"status": "fit_committed", "role": task,
            "checkpoint_sha256": result["checkpoint_sha256"],
            "process_must_exit": True}


def _meta_directory(variant: str) -> Path:
    if variant not in VARIANTS:
        raise ValueError("unknown A08 variant")
    return EVIDENCE / "meta_predictions" / variant


def generate_meta_predictions(admission) -> dict:
    inspected, _frozen, authorization = verify_authorization()
    if any(_verified_base_marker(role, inspected) is None for role in BASE_ROLES):
        raise PermissionError("all five A08 base fits are required")
    from .research_scale import routed_specialist_predictions
    from .research_scale_experiment import SequenceView, verify_meta_predictions
    for variant in VARIANTS:
        manifest = _meta_directory(variant) / "manifest.json"
        if manifest.exists():
            verify_meta_predictions(_meta_directory(variant), inspected["memberships"]["meta"])
    if all((_meta_directory(variant) / "manifest.json").exists() for variant in VARIANTS):
        return {"status": "meta_predictions_complete", "process_must_exit": True}
    reader = _open_reader(inspected, authorization, admission)
    try:
        raw_view = SequenceView(reader, inspected["memberships"]["meta"],
                                check=admission.check)
        with np.load(_local(inspected["config"]["reuse"]["base_scaler"]),
                     allow_pickle=False) as arrays:
            scaler = (arrays["mean"].copy(), arrays["scale"].copy())
        gate = _load_gate(inspected)
        with ExitStack() as stack:
            global_model = _load_base_native(stack, "G96", inspected)
            specialists = [_load_base_native(stack, f"E{index}", inspected)
                           for index in range(1, 5)]
            hashes = {variant: {} for variant in VARIANTS}
            for variant in VARIANTS:
                _meta_directory(variant).mkdir(parents=True, exist_ok=True)
            for position, seq in enumerate(raw_view.ids):
                admission.check()
                raw, _, _ = raw_view.get(seq)
                scaled = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
                global_prediction = global_model(scaled)
                route, selected = routed_specialist_predictions(
                    raw, scaled, gate, specialists
                )
                for variant in VARIANTS:
                    specialist = selected if variant == VARIANTS[0] else np.zeros_like(selected)
                    path = _meta_directory(variant) / f"{position}.npz"
                    if path.exists():
                        with np.load(path, allow_pickle=False) as saved:
                            if (int(saved["seq_ix"]) != seq
                                    or int(saved["route"]) != route
                                    or not np.array_equal(saved["global_prediction"], global_prediction)
                                    or not np.array_equal(saved["specialist"], specialist)):
                                raise ValueError("partial A08 Meta prediction changed")
                    else:
                        with path.open("xb") as stream:
                            np.savez(stream, seq_ix=np.int64(seq), route=np.int64(route),
                                     global_prediction=global_prediction,
                                     specialist=specialist)
                    hashes[variant][path.name] = file_hash(path)
            for variant in VARIANTS:
                directory = _meta_directory(variant)
                manifest = {
                    "seq_ix": list(raw_view.ids), "files_sha256": hashes[variant],
                    "routing": "predicted causal prefix rows0..98",
                    "global": "G96", "specialist": (
                        "selected H96 E" if variant == VARIANTS[0] else "exact zero"
                    ),
                }
                _write_or_verify_json(
                    directory / "manifest.json", manifest,
                    "partial A08 Meta manifest changed",
                )
                verify_meta_predictions(directory, raw_view.ids)
    finally:
        reader.close()
    return {"status": "meta_predictions_complete", "process_must_exit": True}


def _residual_config(inspected: dict) -> dict:
    neural = inspected["config"]["neural"]
    return {
        "neural_training": {
            "learning_rate": neural["learning_rate"],
            "betas": neural["betas"], "epsilon": neural["epsilon"],
            "weight_decay": neural["weight_decay_ndim_ge_2"],
            "amsgrad": neural["amsgrad"], "foreach": neural["foreach"],
            "fused": neural["fused"],
        },
        "linear_control": {"ridge_lambda": inspected["config"]["linear"]["ridge_lambda"]},
    }


def _scaled_meta(inspected: dict, reader, admission):
    from .research_scale_experiment import SequenceView
    with np.load(_local(inspected["config"]["reuse"]["base_scaler"]),
                 allow_pickle=False) as arrays:
        scaler = (arrays["mean"].copy(), arrays["scale"].copy())
    return SequenceView(reader, inspected["memberships"]["meta"], scaler=scaler,
                        check=admission.check)


def _oof_fold_directory(fold: int, variant: str) -> Path:
    if fold not in range(4) or variant not in VARIANTS:
        raise ValueError("invalid A08 OOF fold/variant")
    return EVIDENCE / "oof" / f"fold{fold}" / variant


def _fit_oof_fold(inspected: dict, authorization: dict, admission,
                  fold: int, variant: str) -> dict:
    directory = _oof_fold_directory(fold, variant)
    if complete := _verified_marker(directory):
        return complete
    from .research_scale_experiment import MetaView, fold_training_ids
    from .research_shared import fit_or_load_residual_pair
    held = inspected["folds"][fold]
    train_ids = fold_training_ids(
        inspected["memberships"]["meta"], inspected["folds"], fold
    )
    reader = _open_reader(inspected, authorization, admission)
    try:
        scaled = _scaled_meta(inspected, reader, admission)
        training = MetaView(
            scaled, _meta_directory(variant), inspected["memberships"]["meta"], train_ids
        )
        training.fit_weight_mean()
        directory.mkdir(parents=True, exist_ok=True)
        membership = {
            "train": train_ids, "holdout": held,
            "weight_mean": training.weight_mean.tolist(),
        }
        membership_path = directory / "membership.json"
        if membership_path.exists():
            if _read_json(membership_path) != membership:
                raise ValueError("partial A08 fold membership changed")
        else:
            write_json(membership_path, membership, exclusive=True)
        predict_r, predict_lin = fit_or_load_residual_pair(
            training, directory / "models", _residual_config(inspected),
            device="cuda", native_library=_native_library(inspected),
            check=admission.check,
        )
        held_view = MetaView(
            scaled, _meta_directory(variant), inspected["memberships"]["meta"], held
        )
        outputs = {
            name: np.lib.format.open_memmap(
                directory / f"{name}.npy", mode="w+", dtype=np.float32,
                shape=(len(held), 20_000, 2),
            ) for name in ("R", "LIN")
        }
        for position, seq in enumerate(held):
            admission.check()
            values, _, _ = held_view.get(seq)
            outputs["R"][position] = predict_r(values)
            outputs["LIN"][position] = predict_lin(values)
        for values in outputs.values():
            values.flush()
            mapping = getattr(values, "_mmap", None)
            if mapping is not None:
                mapping.close()
        files = {
            "membership.json": file_hash(membership_path),
            "R.npy": file_hash(directory / "R.npy"),
            "LIN.npy": file_hash(directory / "LIN.npy"),
        }
        files.update(_pair_file_hashes(directory / "models"))
        complete = {"status": "complete", "fold": fold, "variant": variant,
                    "holdout": held, "files_sha256": files}
        write_json(directory / "complete.json", complete, exclusive=True)
        return complete
    finally:
        reader.close()


def _score_oof(inspected: dict, authorization: dict, admission) -> dict:
    output = EVIDENCE / "oof" / "result.json"
    if output.exists():
        return _read_json(output)
    from .metric import GlobalWeightedPearson
    from .research_scale_experiment import CONTROLS, MetaView, meta_gate
    meta = inspected["memberships"]["meta"]
    index = {seq: position for position, seq in enumerate(meta)}
    metrics = {variant: {name: GlobalWeightedPearson() for name in CONTROLS}
               for variant in VARIANTS}
    coverage = {variant: np.zeros(len(meta), np.int8) for variant in VARIANTS}
    reader = _open_reader(inspected, authorization, admission)
    arrays = {}
    try:
        scaled = _scaled_meta(inspected, reader, admission)
        for fold, held in enumerate(inspected["folds"]):
            for variant in VARIANTS:
                directory = _oof_fold_directory(fold, variant)
                if _verified_marker(directory) is None:
                    raise PermissionError("all A08 OOF folds must complete before scoring")
                arrays[(fold, variant)] = {
                    name: np.load(directory / f"{name}.npy", mmap_mode="r")
                    for name in ("R", "LIN")
                }
        for variant in VARIANTS:
            view = MetaView(scaled, _meta_directory(variant), meta, meta)
            for seq in meta:
                admission.check()
                values, targets, mask = view.get(seq)
                destination = index[seq]
                fold = next(i for i, held in enumerate(inspected["folds"]) if seq in set(held))
                position = inspected["folds"][fold].index(seq)
                coverage[variant][destination] += 1
                global_prediction, specialist = values[:, 116:118], values[:, 118:120]
                predictions = {
                    "G": global_prediction,
                    "E": specialist,
                    "AVG": np.float32(.5) * (global_prediction + specialist),
                    "R": arrays[(fold, variant)]["R"][position],
                    "LIN": arrays[(fold, variant)]["LIN"][position],
                }
                for name, prediction in predictions.items():
                    metrics[variant][name].update(targets, prediction, mask)
        if any(np.any(value != 1) for value in coverage.values()):
            raise ValueError("A08 OOF coverage must equal one")
    finally:
        reader.close()
        for pair in arrays.values():
            for values in pair.values():
                mapping = getattr(values, "_mmap", None)
                if mapping is not None:
                    mapping.close()
    scores = {
        variant: {name: metric.result() for name, metric in values.items()}
        for variant, values in metrics.items()
    }
    from .research_shared import recipe_meta_gate
    gates = {
        VARIANTS[0]: meta_gate(scores[VARIANTS[0]]),
        # The no-E control has a deliberately constant/undefined E diagnostic.
        # Reuse the reviewed A01 gate which validates that exact condition and
        # compares R to G/LIN without pretending E has a Pearson score.
        VARIANTS[1]: recipe_meta_gate("A01", scores[VARIANTS[1]]),
    }
    result = {
        "schema": f"{SCHEMA_STEM}_oof_result_v1", "status": "complete",
        "scores": scores,
        "gates": gates,
        "negative_meta_does_not_prune_final_or_u512": True,
        "coverage": {variant: value.tolist() for variant, value in coverage.items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result, exclusive=True)
    return result


def run_next_oof(admission) -> dict:
    inspected, _frozen, authorization = verify_authorization()
    if any(not (_meta_directory(variant) / "manifest.json").exists()
           for variant in VARIANTS):
        raise PermissionError("A08 Meta predictions are required")
    task = next(((fold, variant) for fold in range(4) for variant in VARIANTS
                 if _verified_marker(_oof_fold_directory(fold, variant)) is None), None)
    if task is None:
        return {"status": "oof_complete",
                "result": _score_oof(inspected, authorization, admission),
                "process_must_exit": True}
    fold, variant = task
    result = _fit_oof_fold(inspected, authorization, admission, fold, variant)
    return {"status": "fold_committed", "fold": fold, "variant": variant,
            "marker_sha256": file_hash(_oof_fold_directory(fold, variant) / "complete.json"),
            "process_must_exit": True, "result": result}


def _final_directory(variant: str) -> Path:
    if variant not in VARIANTS:
        raise ValueError("unknown A08 final variant")
    return EVIDENCE / "final" / variant


def run_next_final(admission) -> dict:
    inspected, _frozen, authorization = verify_authorization()
    if not (EVIDENCE / "oof/result.json").exists():
        raise PermissionError("complete A08 OOF is required")
    task = next((variant for variant in VARIANTS
                 if _verified_marker(_final_directory(variant)) is None), None)
    if task is None:
        return {"status": "final_complete", "process_must_exit": True}
    from .research_scale_experiment import MetaView
    from .research_shared import fit_or_load_residual_pair
    reader = _open_reader(inspected, authorization, admission)
    try:
        scaled = _scaled_meta(inspected, reader, admission)
        view = MetaView(
            scaled, _meta_directory(task), inspected["memberships"]["meta"],
            inspected["memberships"]["meta"],
        )
        view.fit_weight_mean()
        directory = _final_directory(task)
        predict_r, predict_lin = fit_or_load_residual_pair(
            view, directory / "models", _residual_config(inspected),
            device="cuda", native_library=_native_library(inspected),
            check=admission.check,
        )
        del predict_r, predict_lin
        files = _pair_file_hashes(directory / "models")
        result = {"status": "complete", "variant": task,
                  "train_ids": list(view.ids), "files_sha256": files}
        write_json(directory / "complete.json", result, exclusive=True)
    finally:
        reader.close()
    return {"status": "final_committed", "variant": task,
            "marker_sha256": file_hash(_final_directory(task) / "complete.json"),
            "process_must_exit": True}


def _load_final_predictors(stack: ExitStack, variant: str, inspected: dict):
    from .research_gru import NativeResidualGRUPredictor
    from .research_residual import ResidualGRU
    from .research_shared import _load_linear
    directory = _final_directory(variant)
    if _verified_marker(directory) is None:
        raise PermissionError(f"A08 final residuals incomplete: {variant}")
    models = []
    for head in (0, 1):
        checkpoint = directory / "models" / f"R{head}.pt"
        record = _read_json(directory / "models" / f"R{head}.json")
        if record.get("checkpoint_sha256") != file_hash(checkpoint):
            raise ValueError("A08 final residual checkpoint binding changed")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = ResidualGRU(head, 17)
        model.load_state_dict(saved["model"], strict=True)
        predictor = NativeResidualGRUPredictor(
            model.eval(), library=_native_library(inspected)
        )
        stack.callback(predictor.close)
        models.append(predictor)
    linear = _load_linear(directory / "models" / "LIN.npz")
    return models, linear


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
        raise ValueError("undefined A08 U512 metric")
    return {
        "wp_t0": float(values[0]), "wp_t1": float(values[1]),
        "wp": float(values.mean()), "rows": int(np.sum(rows)),
        "undefined_targets": [], "sequence_count": len(moments),
    }


def _verify_benchmark_result(result: dict, inspected: dict) -> dict:
    if (result.get("schema") != f"{SCHEMA_STEM}_u512_v1"
            or result.get("status") != "complete"
            or result.get("membership_sha256") != U512_SHA256
            or result.get("sequence_count") != 512
            or result.get("processed_rows") != 10_240_000
            or result.get("scored_rows") != 10_189_312
            or set(result.get("metrics", {})) != set(BENCHMARK_VARIANTS)
            or set(result.get("deltas", {})) != set(BENCHMARK_VARIANTS)
            or set(result.get("paired_bootstrap", {})) != set(BENCHMARK_VARIANTS)):
        raise ValueError("A08 completed U512 result contract changed")
    for variant in BENCHMARK_VARIANTS:
        directory = EVIDENCE / "benchmark/variants" / variant
        metrics_path = directory / "metrics.json"
        metrics = result["metrics"][variant]
        if (_read_json(metrics_path) != metrics
                or metrics.get("membership_sha256") != U512_SHA256
                or metrics.get("processed_rows") != 10_240_000
                or metrics.get("rows") != 10_189_312
                or metrics.get("predictions_sha256")
                != file_hash(directory / "predictions.npy")
                or metrics.get("moments_sha256") != file_hash(directory / "moments.npz")):
            raise ValueError(f"A08 completed U512 artifact changed: {variant}")
    control = _local(inspected["config"]["comparison"]["control_directory"])
    if result.get("control", {}).get("metrics") != _read_json(control / "metrics.json"):
        raise ValueError("A08 completed U512 control binding changed")
    if (result.get("freeze_sha256") != file_hash(FREEZE)
            or result.get("authorization_sha256") != file_hash(AUTHORIZATION)
            or result.get("native_library_sha256") != file_hash(_native_library(inspected))):
        raise ValueError("A08 completed U512 provenance changed")
    return result


def run_u512(lease) -> dict:
    inspected, frozen, authorization = verify_authorization()
    if any(_verified_marker(_final_directory(variant)) is None for variant in VARIANTS):
        raise PermissionError("both unconditional A08 final fits are required")
    benchmark = EVIDENCE / "benchmark"
    result_path = benchmark / "result.json"
    if result_path.exists():
        return _verify_benchmark_result(_read_json(result_path), inspected)
    from .research import MOMENT_NAMES, paired_comparison
    from .research_residual import (corrected_prediction, predict_linear_residual,
                                    residual_features)
    from .research_scale import routed_specialist_predictions
    from .research_scale_compare import ExactReader

    ids = list(inspected["u512"]["ordered_seq_ix"])
    if canonical_hash(ids) != U512_SHA256:
        raise ValueError("A08 exact ordered U512 changed")
    benchmark.mkdir(parents=True, exist_ok=True)
    variants_root = benchmark / "variants"
    variants_root.mkdir(exist_ok=True)
    progress_path = benchmark / "progress.json"
    progress = _read_json(progress_path) if progress_path.exists() else {"next_index": 0}
    mode = "r+" if progress_path.exists() else "w+"
    shape = (len(ids), 20_000, 2)
    predictions, moments = {}, {}
    rows = np.lib.format.open_memmap(
        benchmark / "rows.npy", mode=mode, dtype=np.int64, shape=(len(ids),)
    )
    for variant in BENCHMARK_VARIANTS:
        directory = variants_root / variant
        directory.mkdir(exist_ok=True)
        predictions[variant] = np.lib.format.open_memmap(
            directory / "predictions.npy", mode=mode, dtype=np.float32, shape=shape
        )
        moments[variant] = np.lib.format.open_memmap(
            directory / "moments.npy", mode=mode, dtype=np.float64,
            shape=(len(ids), len(MOMENT_NAMES), 2),
        )
    protocol = {
        "evaluation": {"seq_ix": ids},
        "source_binding": authorization["source_binding"],
    }
    reader = ExactReader(protocol, inspected["memberships"]["meta"])
    with np.load(_local(inspected["config"]["reuse"]["base_scaler"]),
                 allow_pickle=False) as arrays:
        scaler = (arrays["mean"].copy(), arrays["scale"].copy())
    gate = _load_gate(inspected)
    try:
        with ExitStack() as stack:
            global_model = _load_base_native(stack, "G96", inspected)
            specialists = [_load_base_native(stack, f"E{index}", inspected)
                           for index in range(1, 5)]
            residual = {}
            linear = {}
            for base_variant in VARIANTS:
                residual[base_variant], linear[base_variant] = _load_final_predictors(
                    stack, base_variant, inspected
                )
            for index in range(int(progress["next_index"]), len(ids)):
                lease.check()
                seq = ids[index]
                raw, targets, mask = reader(seq)
                scaled = np.ascontiguousarray(
                    (raw - scaler[0]) / scaler[1], dtype=np.float32
                )
                global_prediction = global_model(scaled)
                route, selected = routed_specialist_predictions(
                    raw, scaled, gate, specialists
                )
                for base_variant in VARIANTS:
                    specialist = (selected if base_variant == VARIANTS[0]
                                  else np.zeros_like(selected))
                    features = residual_features(
                        scaled, route, global_prediction, specialist
                    )
                    prediction = global_prediction.copy()
                    for head, model in enumerate(residual[base_variant]):
                        correction, _ = model.forward_chunk(features)
                        prediction = corrected_prediction(
                            prediction, correction[:, 0], head
                        )
                    lin_prediction = predict_linear_residual(linear[base_variant], features)
                    if (prediction.dtype != np.float32
                            or prediction.shape != (20_000, 2)
                            or not np.isfinite(prediction).all()
                            or not np.isfinite(lin_prediction).all()):
                        raise ValueError("invalid A08 U512 prediction")
                    for variant, values in (
                        (base_variant, prediction),
                        (f"{base_variant}-LIN", lin_prediction),
                    ):
                        predictions[variant][index] = values
                        packed, sequence_rows = _sequence_moments(
                            targets, values, mask
                        )
                        moments[variant][index] = packed
                        rows[index] = sequence_rows
                if (index + 1) % 8 == 0 or index + 1 == len(ids):
                    rows.flush()
                    for variant in BENCHMARK_VARIANTS:
                        predictions[variant].flush(); moments[variant].flush()
                    _replace_json(
                        progress_path,
                        {"next_index": index + 1, "last_seq_ix": seq},
                    )
    finally:
        reader.close()
    if (not np.all(rows == 19_901)
            or int(np.sum(rows, dtype=np.int64)) != 10_189_312):
        raise ValueError("A08 U512 scored-row coverage changed")
    metrics, comparisons, deltas = {}, {}, {}
    control = _local(inspected["config"]["comparison"]["control_directory"])
    control_metrics = _read_json(control / "metrics.json")
    for variant in BENCHMARK_VARIANTS:
        directory = variants_root / variant
        moments_path = directory / "moments.npz"
        expected_moments = np.asarray(moments[variant])
        expected_rows = np.asarray(rows)
        if moments_path.exists():
            with np.load(moments_path, allow_pickle=False) as saved:
                if (not np.array_equal(saved["seq_ix"], np.asarray(ids, np.int64))
                        or not np.array_equal(saved["moments"], expected_moments)
                        or not np.array_equal(saved["rows"], expected_rows)
                        or list(saved["names"]) != list(MOMENT_NAMES)):
                    raise ValueError("partial A08 U512 moments changed")
        else:
            np.savez(moments_path, seq_ix=np.asarray(ids, np.int64),
                     moments=expected_moments, rows=expected_rows,
                     names=np.asarray(MOMENT_NAMES))
        metrics[variant] = _metric_from_moments(
            expected_moments, expected_rows
        )
        metrics[variant].update({
            "processed_rows": 10_240_000, "membership_sha256": U512_SHA256,
            "predictions_sha256": file_hash(directory / "predictions.npy"),
            "moments_sha256": file_hash(moments_path),
        })
        if metrics[variant]["rows"] != 10_189_312:
            raise ValueError("incomplete A08 exact U512 metric")
        metrics_path = directory / "metrics.json"
        if metrics_path.exists():
            if _read_json(metrics_path) != metrics[variant]:
                raise ValueError("partial A08 U512 metrics changed")
        else:
            write_json(metrics_path, metrics[variant], exclusive=True)
        comparisons[variant] = paired_comparison(directory, control)
        deltas[variant] = {
            key: metrics[variant][key] - control_metrics[key]
            for key in ("wp_t0", "wp_t1", "wp")
        }
    for mapping in (predictions, moments):
        for values in mapping.values():
            values.flush()
            handle = getattr(values, "_mmap", None)
            if handle is not None:
                handle.close()
    rows.flush()
    handle = getattr(rows, "_mmap", None)
    if handle is not None:
        handle.close()
    lease.check(phase="completion")
    result = {
        "schema": f"{SCHEMA_STEM}_u512_v1", "status": "complete",
        "cohort": "U512", "development_reused": True,
        "membership_sha256": U512_SHA256, "sequence_count": 512,
        "processed_rows": 10_240_000, "scored_rows": 10_189_312,
        "metrics": metrics, "deltas": deltas,
        "paired_bootstrap": comparisons,
        "control": {
            "recipe": inspected["config"]["comparison"]["control"],
            "directory": inspected["config"]["comparison"]["control_directory"],
            "metrics": control_metrics,
        },
        "meta": _read_json(EVIDENCE / "oof/result.json"),
        "freeze_sha256": file_hash(FREEZE),
        "authorization_sha256": file_hash(AUTHORIZATION),
        "native_library_sha256": file_hash(_native_library(inspected)),
        "resources": lease.health_snapshot(),
    }
    write_json(result_path, result, exclusive=True)
    return _verify_benchmark_result(result, inspected)


def _format_number(value: float) -> str:
    return f"{value:.6f}".replace(".", ",")


def _publication_rows(result: dict) -> dict[str, str]:
    config = _config()
    _validate_recipe(config)
    labels = dict(zip(VARIANTS, config["coverage"]["publication_rows"], strict=True))
    rows = {}
    for variant, label in labels.items():
        score = result["metrics"][variant]
        delta = result["deltas"][variant]["wp"]
        ci = result["paired_bootstrap"][variant]["ci95_delta_mean"]
        evidence = EVIDENCE.relative_to(ROOT).as_posix()
        link = f"../{evidence}/benchmark/variants/{variant}/metrics.json"
        if PROTOCOL_VERSION == "a15":
            rows[variant] = (
                f"| [{label}]({link}) | U512 | {_format_number(score['wp_t0'])} | "
                f"{_format_number(score['wp_t1'])} | **{_format_number(score['wp'])}** | "
                f"**{_format_number(delta)}** |  | Сопоставимый development-результат; "
                f"paired 95% CI Δ к контролю [{_format_number(ci[0])}; {_format_number(ci[1])}] |"
            )
        else:
            rows[variant] = (
                f"| [{label}]({link}) | U512 | {_format_number(score['wp_t0'])} | "
                f"{_format_number(score['wp_t1'])} | **{_format_number(score['wp'])}** | "
                f"**{_format_number(delta)}** | Сопоставимый development-результат; "
                f"paired 95% CI Δ к контролю [{_format_number(ci[0])}; {_format_number(ci[1])}] |"
            )
    return rows


def _insert_a15_publication_rows(text: str, replacements: dict[str, str],
                                 result: dict) -> str:
    header = "| Модель / рецепт | Этап · выборка | WP t0 | WP t1 | Средний WP | Прирост к контролю | Submissions | Итог |"
    if text.count(header) != 1:
        raise ValueError("model_results must retain one canonical eight-column table")
    lines = text.splitlines()
    header_index = lines.index(header)
    if header_index + 1 >= len(lines) or not lines[header_index + 1].startswith("|---"):
        raise ValueError("model_results table separator changed")
    end = header_index + 2
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    for variant, replacement in replacements.items():
        label = _config()["coverage"]["publication_rows"][VARIANTS.index(variant)]
        exact = [line for line in lines if line == replacement]
        collisions = [line for line in lines if label in line and line != replacement]
        if exact and not collisions:
            continue
        if exact or collisions:
            raise ValueError(f"A15 publication row collision: {label}")
        score = float(result["metrics"][variant]["wp"])
        insert_at = end
        for index in range(header_index + 2, end):
            cells = [cell.strip() for cell in lines[index].split("|")]
            if len(cells) < 7:
                continue
            try:
                existing = float(cells[5].replace("**", "").replace(",", "."))
            except ValueError:
                continue
            if existing < score:
                insert_at = index
                break
        lines.insert(insert_at, replacement)
        end += 1
    return "\n".join(lines) + "\n"


def publish(result: dict, lease) -> dict:
    if (result.get("status") != "complete"
            or result.get("membership_sha256") != U512_SHA256):
        raise ValueError("complete exact A08 U512 result required")
    document = ROOT / "docs/model_results.md"
    config = _config()
    _validate_recipe(config)
    labels = dict(zip(VARIANTS, config["coverage"]["publication_rows"], strict=True))
    replacements = _publication_rows(result)
    with lease.pool.document_lock("model_results"):
        text = document.read_text(encoding="utf-8")
        if PROTOCOL_VERSION == "a15":
            text = _insert_a15_publication_rows(text, replacements, result)
            temporary = document.with_suffix(".md.a15.tmp")
            temporary.write_text(text, encoding="utf-8")
            os.replace(temporary, document)
            marker = {
                "status": "published",
                "result_sha256": file_hash(EVIDENCE / "benchmark/result.json"),
                "model_results_sha256": file_hash(document),
                "rows": list(labels.values()),
            }
            write_json(EVIDENCE / "publication.json", marker, exclusive=True)
            return marker
        if text.count("| Модель / рецепт | Этап · выборка | WP t0 | WP t1 | Средний WP | Прирост к контролю | Итог |") != 1:
            raise ValueError("model_results must retain one canonical table")
        for variant, label in labels.items():
            prefix = f"| {label} |"
            rows = [line for line in text.splitlines() if line.startswith(prefix)]
            replacement = replacements[variant]
            published_prefix = f"| [{label}]("
            published_rows = [line for line in text.splitlines()
                              if line.startswith(published_prefix)]
            if len(rows) == 1 and "U512 · план" in rows[0] and not published_rows:
                text = text.replace(rows[0], replacement)
            elif not rows and published_rows == [replacement]:
                pass  # Crash recovery after atomic document replace, before marker.
            else:
                raise ValueError(f"expected one unchanged or exact published A08 row: {label}")
        temporary = document.with_suffix(".md.a08.tmp")
        temporary.write_text(text + ("" if text.endswith("\n") else "\n"), encoding="utf-8")
        os.replace(temporary, document)
    marker = {
        "status": "published", "result_sha256": file_hash(EVIDENCE / "benchmark/result.json"),
        "model_results_sha256": file_hash(document), "rows": list(labels.values()),
    }
    write_json(EVIDENCE / "publication.json", marker, exclusive=True)
    return marker


def run_benchmark(lease) -> dict:
    result = run_u512(lease)
    publication_path = EVIDENCE / "publication.json"
    if publication_path.exists():
        publication = _read_json(publication_path)
        if publication.get("result_sha256") != file_hash(EVIDENCE / "benchmark/result.json"):
            raise ValueError("A08 publication/result binding changed")
        labels = _config()["coverage"]["publication_rows"]
        expected = set(_publication_rows(result).values())
        with lease.pool.document_lock("model_results"):
            rows = set((ROOT / "docs/model_results.md").read_text(encoding="utf-8").splitlines())
        if not expected <= rows or publication.get("rows") != labels:
            raise ValueError("A08 published model_results rows changed")
    else:
        publication = publish(result, lease)
    return {"status": "benchmark_complete", "result": result,
            "publication": publication, "process_must_exit": True}


def status() -> dict:
    inspected = inspect_protocol()
    result = {
        "experiment": EXPERIMENT_ID, "recipe": RECIPE_ID,
        "freeze": FREEZE.exists(), "authorization": AUTHORIZATION.exists(),
        "active_policy": str(inspected["active_policy"].relative_to(ROOT)),
        "pending_resource_sha256": inspected["pending_resource"]["sha256"],
        "evidence": inspected["evidence_exists"],
        "data_opened": False,
    }
    if FREEZE.exists():
        result["freeze_sha256"] = file_hash(FREEZE)
    if AUTHORIZATION.exists():
        result["authorization_sha256"] = file_hash(AUTHORIZATION)
    return result


def _stage_preparation(inspected: dict, frozen: dict, authorization: dict, lease) -> dict:
    marker = EVIDENCE / "stage_preparation.json"
    if marker.exists():
        return _read_json(marker)
    lease.check()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    documents = {
        "protocol.json": frozen,
        "authorization.json": authorization,
        "resource_policy.json": _read_json(inspected["active_policy"]),
    }
    for name, value in documents.items():
        path = EVIDENCE / name
        if path.exists():
            if _read_json(path) != value:
                raise ValueError(f"partial A08 preparation binding changed: {name}")
        else:
            write_json(path, value, exclusive=True)
    native_library = _native_library(inspected)
    native_build = native_library.with_suffix(".build.json")
    if not native_library.is_file() or not native_build.is_file():
        raise FileNotFoundError("frozen versioned common native H96 build is missing")
    files = {name: file_hash(EVIDENCE / name) for name in documents}
    files.update({
        str(native_library.relative_to(ROOT)).replace("\\", "/"): file_hash(native_library),
        str(native_build.relative_to(ROOT)).replace("\\", "/"): file_hash(native_build),
    })
    lease.check(phase="completion")
    result = {"status": "complete", "stage": "preparation",
              "files_sha256": files, "health": lease.health_snapshot()}
    write_json(marker, result, exclusive=True)
    return result


def run_stage(stage: str) -> dict:
    if stage not in ("preparation", "base", "meta", "oof", "final", "benchmark"):
        raise ValueError("unsupported A08 stage")
    inspected, frozen, authorization = verify_authorization()
    if stage != "preparation" and not (EVIDENCE / "stage_preparation.json").exists():
        raise PermissionError("A08 preparation stage is required")
    from .research_parallel import WorkerPool
    pool = WorkerPool(inspected["active_policy"])
    cuda = stage in ("base", "oof", "final")
    with pool.acquire(WORKER_ID, stage, cuda=cuda) as lease:
        actions = {
            "preparation": lambda: _stage_preparation(
                inspected, frozen, authorization, lease
            ),
            "base": lambda: run_next_base(lease),
            "meta": lambda: generate_meta_predictions(lease),
            "oof": lambda: run_next_oof(lease),
            "final": lambda: run_next_final(lease),
            "benchmark": lambda: run_benchmark(lease),
        }
        result = actions[stage]()
        result.setdefault("health", lease.health_snapshot())
        return result

