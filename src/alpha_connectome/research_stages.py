"""Later-stage data views, reusing the frozen P1 causal feature/scoring code.

Each stage fits its own scaler on its own complete Fit sequences. Evaluation
roles stay inaccessible until the coordinator records their selection barrier.
This file does not choose a model, train it, or open an evaluation role.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq

from .data import footer_sha256, validate_schema
from .paths import load_data_paths
from .research import (
    EVIDENCE, ROOT, PopulationMoments, ResearchStore, _load_source_manifest,
    canonical_hash, expanded_features, file_hash, utc_now, versions, write_json,
)


def memberships_for(stage: str) -> dict:
    manifest = _load_source_manifest()
    if stage not in ("P2", "P3"):
        raise ValueError("only the previously reserved P2/P3 memberships are supported")
    result = {role: manifest["pool_seq_ix"][role][:count]
              for role, count in manifest["future_views"][stage].items()}
    result["meta_fit"] = manifest["pool_seq_ix"]["meta"][:384]
    result["meta_tune"] = manifest["pool_seq_ix"]["meta"][384:512]
    flat = [seq_ix for ids in result.values() for seq_ix in ids]
    if len(flat) != len(set(flat)) or any(not ids for ids in result.values()):
        raise ValueError("stage membership is not a partition of whole sequences")
    return result


def validate_gate(root: Path, role: str, gate: dict | None = None) -> None:
    """Authenticate the locked choices before exposing downstream rows."""
    root = Path(root)
    if role not in ("meta", "compare", "confirm"):
        raise ValueError("unknown downstream gate")
    path = root / f"{role}_open.json"
    if gate is None:
        if not path.is_file():
            raise PermissionError(f"{role} gate is closed")
        gate = json.loads(path.read_text(encoding="utf-8"))
    choices = gate.get("selection_sha256")
    if not isinstance(choices, dict) or not choices:
        raise ValueError("gate must bind its selections")
    families = {}
    for recipe_id, digest in choices.items():
        if recipe_id == "evaluation_plan":
            choice_path = root / "evaluation_plan.json"
        else:
            if Path(recipe_id).name != recipe_id or recipe_id in (".", ".."):
                raise ValueError("invalid selection identifier")
            choice_path = root / "selections" / f"{recipe_id}.json"
        if file_hash(choice_path) != digest:
            raise ValueError(f"selection changed after {role} opening: {recipe_id}")
        value = json.loads(choice_path.read_text(encoding="utf-8"))
        if recipe_id != "evaluation_plan":
            families.setdefault(value.get("family"), set()).add(digest)
    if role == "meta":
        meta_path = root / "meta_protocol.json"
        if gate.get("meta_protocol_sha256") != file_hash(meta_path):
            raise ValueError("Meta protocol changed after opening")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        bases = gate.get("base_selection_sha256")
        if not bases or bases != meta.get("base_selection_sha256"):
            raise ValueError("Meta base selection binding differs")
        if any(digest not in families.get(family, set()) for family, digest in bases.items()):
            raise ValueError("Meta base selection changed or names a different family")
    else:
        if "evaluation_plan" not in choices:
            raise ValueError("evaluation gate must bind its plan")
        plan = json.loads((root / "evaluation_plan.json").read_text(encoding="utf-8"))
        if root.name == "P3" and role == "confirm":
            sources = plan.get("code_sha256")
            required = {"scripts/research_confirm.py", "src/alpha_connectome/research_blend.py"}
            if not isinstance(sources, dict) or not required.issubset(sources):
                raise ValueError("P3 Confirm plan must bind the confirmation and blend source")
            project = ROOT.resolve()
            for name, digest in sources.items():
                if not isinstance(name, str) or Path(name).is_absolute():
                    raise ValueError("Confirm source must use a project-relative path")
                source = (project / name).resolve()
                if not source.is_relative_to(project) or file_hash(source) != digest:
                    raise ValueError("Confirm source changed after implementation freeze")
        if gate.get("meta_selection_sha256", {}) != plan.get("meta_selection_sha256", {}):
            raise ValueError("evaluation gate's Meta choices differ from its plan")
        evidence = root.parent.resolve()
        for name, digest in plan["additional_locks"].items():
            artifact = (evidence / name).resolve()
            if not artifact.is_relative_to(evidence) or file_hash(artifact) != digest:
                raise ValueError("additional pipeline selection changed after opening")


class StageStore(ResearchStore):
    """Use ResearchStore's exact raw reader, scaler and feature implementation."""

    def __init__(self, stage: str, *, preparing=False):
        if stage not in ("P2", "P3"):
            raise ValueError("unknown follow-up stage")
        self.stage = stage
        self.root = EVIDENCE / stage
        self.protocol = json.loads((self.root / "protocol.json").read_text(encoding="utf-8"))
        if self.protocol["status"] != "frozen" or not self.protocol["run_permission"]:
            raise ValueError("stage is not frozen/authorized")
        if self.protocol["memberships"] != memberships_for(stage):
            raise ValueError("stage differs from the reserved memberships")
        if self.protocol["preprocessing_code_sha256"] != file_hash(Path(__file__).with_name("research.py")):
            raise ValueError("shared causal preprocessing changed")
        if self.protocol["stage_preprocessing_code_sha256"] != file_hash(__file__):
            raise ValueError("stage preprocessing changed after freeze")
        if stage == "P3" and self.protocol.get("p2_decision_sha256") != file_hash(EVIDENCE / "P2/decision.json"):
            raise ValueError("P2 decision changed after P3 freeze")
        self._roles = {seq_ix: role for role, ids in self.protocol["memberships"].items() for seq_ix in ids}
        self.cache = self.root / "cache"
        self.cache.mkdir(exist_ok=True)
        self.path = load_data_paths().train
        source = self.protocol["source"]["observed"]
        if self.path.stat().st_size != source["bytes"] or footer_sha256(self.path) != source["footer_sha256"]:
            raise ValueError("source fingerprint changed")
        self.parquet = pq.ParquetFile(self.path)
        validate_schema(self.parquet.schema_arrow, "train")
        self.index = self._index()
        self.scalers = {}
        if not preparing:
            ready = json.loads((self.root / "ready.json").read_text(encoding="utf-8"))
            if ready["protocol_sha256"] != file_hash(self.root / "protocol.json"):
                raise ValueError("stage preparation binding changed")
            for representation in ("X0", "X1"):
                if ready["scaler_sha256"][representation] != file_hash(self.root / f"scaler_{representation}.npz"):
                    raise ValueError("stage scaler changed")
            if ready["weight_mean_sha256"] != file_hash(self.root / "weight_mean.npy"):
                raise ValueError("stage loss normalization changed")
            self._load_scalers()

    def _check_access(self, seq_ix):
        if seq_ix not in self._roles:
            raise ValueError("sequence outside frozen stage")
        role = self._roles[seq_ix]
        if role not in ("fit", "tune"):
            gate = "meta" if role.startswith("meta_") else role
            validate_gate(self.root, gate)

    def get(self, seq_ix, representation="X0"):
        if representation != "X1" or self.protocol["cache_X1"]:
            return super().get(seq_ix, representation)
        # P3 computes the same X1 arithmetic on demand, avoiding a large X1 cache.
        raw, targets, mask = self._raw(seq_ix)
        mean, scale = self.scalers["X1"]
        values = (expanded_features(raw, "X1") - mean) / scale
        if not np.isfinite(values).all():
            raise ValueError("nonfinite transformed features")
        return values, targets, mask


def prepare_stage(stage: str, recipe_path: Path) -> dict:
    """Freeze before learned preprocessing; prime only Fit/Tune with one writer."""
    started = time.monotonic()
    recipe_path = Path(recipe_path).resolve()
    root = EVIDENCE / stage
    if not recipe_path.is_relative_to(root.resolve()):
        raise ValueError("stage recipe must be inside its own evidence directory")
    if (root / "ready.json").exists() or (root / "protocol.json").exists():
        raise FileExistsError("stage already prepared or attempted; do not overwrite")
    if stage == "P2" and not (EVIDENCE / "P1_extensions/compare_open.json").exists():
        raise PermissionError("finish P1 selection before preparing the follow-up")
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if stage == "P3":
        decision_path = EVIDENCE / "P2/decision.json"
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        if (decision.get("status") != "frozen"
                or recipe["protocol"].get("p2_decision_sha256") != file_hash(decision_path)
                or recipe["protocol"].get("p3_plan") != decision.get("p3_plan")):
            raise ValueError("P3 recipe is not bound to the frozen P2 decision")
    manifest = _load_source_manifest()
    members = memberships_for(stage)
    split_path = root / "split.json"
    write_json(split_path, {"status": "frozen", "run_permission": True, "seed": 17,
                           "memberships": members, "parent_manifest_sha256": file_hash(ROOT / "configs/pilot_wave1_split.json"),
                           "membership_sha256": canonical_hash(members)}, exclusive=True)
    declared_split = (ROOT / recipe["protocol"]["split_manifest"]).resolve()
    if declared_split != split_path.resolve():
        raise ValueError("recipe must name this stage's split.json")
    base = json.loads((EVIDENCE / "P1/protocol.json").read_text(encoding="utf-8"))
    protocol = deepcopy(base)
    protocol.update(id=f"research_20261101/{stage}", frozen_utc=utc_now(),
                    source_recipe_sha256=file_hash(recipe_path), source_manifest_sha256=file_hash(split_path),
                    memberships=members, membership_sha256=canonical_hash(members), versions=versions(),
                    stage_preprocessing_code_sha256=file_hash(__file__), cache_X1=(stage == "P2"),
                    compare_barrier="all declared base and meta selections locked before evaluation",
                    preprocessing_refit=True)
    if stage == "P3":
        protocol["p2_decision_sha256"] = recipe["protocol"]["p2_decision_sha256"]
        protocol["p3_plan"] = recipe["protocol"]["p3_plan"]
    write_json(root / "protocol.json", protocol, exclusive=True)
    store = StageStore(stage, preparing=True)
    moments = {"X0": PopulationMoments(112), "X1": PopulationMoments(448)}
    weights = np.zeros(2, np.float64)
    scored_rows = 0
    for number, seq_ix in enumerate(store.ids("fit"), 1):
        x, y, mask = store._raw(seq_ix)
        for representation in moments:
            moments[representation].update(expanded_features(x, representation))
        clipped = np.clip(np.asarray(y[mask], np.float32), -2, 2)
        weights += np.abs(clipped).sum(axis=0, dtype=np.float64)
        scored_rows += int(mask.sum())
        if number % 128 == 0:
            print(json.dumps({"stage": stage, "scaler_fit_sequences": number}), flush=True)
    for representation, moment in moments.items():
        mean, scale = moment.scaler()
        np.savez(root / f"scaler_{representation}.npz", mean=mean, scale=scale)
    np.save(root / "weight_mean.npy", (weights / scored_rows).astype(np.float32))
    store._load_scalers()
    source_hashes = {}
    for role in ("fit", "tune"):
        for seq_ix in store.ids(role):
            for representation in ("X0", "X1"):
                store.get(seq_ix, representation)
            source_hashes[str(seq_ix)] = store.raw_hash(seq_ix)
    ready = {"status": "ready", "stage": stage, "created_utc": utc_now(),
             "protocol_sha256": file_hash(root / "protocol.json"),
             "scaler_sha256": {rep: file_hash(root / f"scaler_{rep}.npz") for rep in moments},
             "weight_mean_sha256": file_hash(root / "weight_mean.npy"),
             "fit_input_rows": moments["X0"].count, "fit_scored_rows": scored_rows,
             "source_array_hashes": source_hashes, "wall_seconds": time.monotonic() - started,
             "evaluation_values_read": False}
    write_json(root / "ready.json", ready, exclusive=True)
    return ready
