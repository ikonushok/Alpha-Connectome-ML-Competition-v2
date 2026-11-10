"""C2/C3 MetaFit-only linear pilots; no implicit stage creation or data access.

API: fit_meta(store, [ridge_root, gru_root], output_dir, kind), load_meta(path),
evaluate_meta(store, role, [ridge_root, gru_root], model_or_path, output_dir).
The store supplies ids(role) and iter_sequences(role, 'X0'), yielding the real
P2-Fit-scaled raw112, original targets and boolean mask, one whole sequence.
Required coordinator-owned metadata schemas are specified in API_CONTRACT.
There is deliberately no CLI that opens a real store or fits these pilots.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import time

import numpy as np

from .data import SEQUENCE_LENGTH
from .research import ROOT, PopulationMoments, canonical_hash, evaluate, file_hash, utc_now, versions, write_json
from .research_blend import _Bases
from .research_ridge import WeightedMoments

SOURCE_MANIFEST = ROOT / "configs/pilot_wave1_split.json"
EXPECTED_COUNTS = {"fit": 512, "tune": 128, "meta_fit": 384, "meta_tune": 128, "compare": 256}
CHUNK_ROWS = 4096
SPEC = {
    "schema": "research_meta_v1", "stage": "P2", "seed": 17,
    "base_order": ["ridge_x1", "gru"], "base_fit": "P2 Fit512 only",
    "base_selection": "P2 Tune128 only; immutable before Meta generation",
    "meta_fit": "manifest meta pool [0:384]", "meta_tune": "manifest meta pool [384:512]",
    "ridge_lambda": 0.001, "objective": "per-target sum(w*error^2)/sum(w) + lambda*||coef||^2",
    "weights": "abs(float32 original target clipped to [-2,2]); never abs(residual)",
    "fit_mask": "need_prediction; no warmup loss",
    "scaler": "independent population mean/std on all 20000 MetaFit rows, including warmup; zero std -> 1",
    "scaler_arithmetic": "float64 moments; float32 mean/std and transforms",
    "solver": "weighted centered normal equations, float64 Cholesky; no retries/jitter",
    "intercept_penalty": 0, "parameter_dtype": "float32", "accumulator_dtype": "float64",
    "inference": "float32, stateless pointwise; final clipping owned by shared canonical scorer",
    "selection": "single fixed lambda/solution; MetaTune evaluation only, no hypersearch/refit",
    "evaluation": "offline saved base predictions; no production streaming-runtime claim",
    "recipes": {
        "C2-STACK": {"features": 4, "order": ["clip(Ridge)[t0,t1]", "clip(GRU)[t0,t1]"],
                     "response": "clip(float32(original y),-2,2)", "prediction": "float32 linear output"},
        "C3-RESIDUAL": {"features": 116, "order": ["P2-scaled raw X0[112]", "clip(GRU)[t0,t1]", "clip(Ridge)[t0,t1]"],
                        "response": "float32(clip(original y)-clip(GRU)); NO residual clipping",
                        "prediction": "clip(GRU) + float32 linear correction",
                        "scope": "G+R with an additional base model; no q/experts/residual GRU"},
    },
}

# Exact producer/consumer contract. All path+sha256 references are checked;
# timestamps enforce selected weights before the Meta gate/prediction generation.
API_CONTRACT = {
    "store": "stage='P2'; root; protocol; ids(role); iter_sequences(role,'X0')->seq_ix,x0_f32,y,mask",
    "roles": ["meta_fit", "meta_tune", "compare"],
    "base_roots": "ordered [ridge_root, gru_root], each with lineage.json and role/{predictions.npy,moments.npz,metrics.json,provenance.json}",
    "reference": {"path": "absolute or repository-relative path within current repository", "sha256": "file SHA256"},
    "meta_protocol.json": ["schema='research_meta_protocol_v1'", "status='frozen'", "run_permission=true",
                           "stage='P2'", "source_manifest_sha256", "stage_protocol_sha256", "stage_ready_sha256",
                           "spec_sha256", "code_sha256=source_hashes()", "memberships", "base_lineage_sha256={ridge_x1,gru}"],
    "meta_open.json": ["meta_protocol_sha256", "base_selection_sha256={ridge_x1,gru}", "opened_utc"],
    "lineage.json": ["schema='research_meta_base_v1'", "family='ridge_x1' or 'gru'", "stage='P2'", "seed=17",
                     "fit_seq_ix", "tune_seq_ix", "stage_protocol_sha256", "fit_binding={path,sha256}",
                     "selection={path,sha256}", "checkpoint={path,sha256}"],
    "linked_fit_binding": ["stage='P2'", "family", "seed=17", "fit_seq_ix", "tune_seq_ix", "protocol_sha256", "started_utc"],
    "linked_selection": ["stage='P2'", "family", "seed=17", "selection_role='tune'",
                         "fit_binding_sha256", "checkpoint={path,sha256}", "locked_utc"],
    "role/provenance.json": ["role", "seq_ix", "lineage_sha256", "selection_sha256", "checkpoint_sha256",
                             "predictions_sha256", "moments_sha256", "created_utc"],
    "compare_open.json": "shared stage barrier plus meta_selection_sha256={kind: SHA(selection.json)}",
    "lifecycle": "retain source, tests, protocol/bindings, selected bases/predictions, scaler, weights, moments and evaluations; remove only owned synthetic scratch",
}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_hashes():
    names = ("research_meta.py", "research_ridge.py", "research_blend.py", "research.py", "metric.py", "data.py", "features.py")
    return {str(Path(__file__).with_name(name).resolve()): file_hash(Path(__file__).with_name(name)) for name in names}


def _reference(reference):
    path = (ROOT / reference["path"]).resolve()
    if not path.is_relative_to(ROOT.resolve()) or file_hash(path) != reference["sha256"]:
        raise ValueError("reference path/SHA mismatch")
    return path


def _time(value):
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("provenance timestamp requires timezone")
    return result


def _stage(store, kind, role):
    if kind not in SPEC["recipes"] or role not in ("meta_fit", "meta_tune", "compare"):
        raise ValueError("unsupported meta recipe/role")
    root = Path(store.root)
    if getattr(store, "stage", None) != "P2":
        raise PermissionError("meta pilot requires a separately authorized P2 stage")
    if role == "meta_fit" and (root / "compare_open.json").exists():
        raise PermissionError("no Meta fit after opening Compare")
    if not (root / "meta_open.json").is_file():
        raise PermissionError("Meta is closed")
    if role == "compare" and not (root / "compare_open.json").is_file():
        raise PermissionError("Compare is closed")
    protocol = _read(root / "meta_protocol.json")
    gate = _read(root / "meta_open.json")
    if (protocol["schema"] != "research_meta_protocol_v1" or protocol["status"] != "frozen"
            or protocol["run_permission"] is not True or protocol["stage"] != "P2"):
        raise PermissionError("Meta protocol is not frozen/authorized")
    if (gate["meta_protocol_sha256"] != file_hash(root / "meta_protocol.json")
            or protocol["spec_sha256"] != canonical_hash(SPEC) or protocol["code_sha256"] != source_hashes()):
        raise ValueError("Meta protocol/spec/code binding mismatch")
    if (file_hash(root / "protocol.json") != protocol["stage_protocol_sha256"]
            or _read(root / "protocol.json") != store.protocol
            or store.protocol["status"] != "frozen" or store.protocol["run_permission"] is not True):
        raise ValueError("P2 protocol binding mismatch")
    ready = _read(root / "ready.json")
    if (file_hash(root / "ready.json") != protocol["stage_ready_sha256"]
            or ready["protocol_sha256"] != protocol["stage_protocol_sha256"]
            or ready["scaler_sha256"]["X0"] != file_hash(root / "scaler_X0.npz")):
        raise ValueError("P2 X0 scaler/preparation binding mismatch")
    manifest = _read(SOURCE_MANIFEST)
    if (file_hash(SOURCE_MANIFEST) != protocol["source_manifest_sha256"]
            or canonical_hash({k: v for k, v in manifest.items() if k != "payload_sha256"}) != manifest["payload_sha256"]):
        raise ValueError("source membership manifest mismatch")
    pool = manifest["pool_seq_ix"]
    members = {r: pool[r][:EXPECTED_COUNTS[r]] for r in ("fit", "tune", "compare")}
    split = EXPECTED_COUNTS["meta_fit"]
    members.update(meta_fit=pool["meta"][:split], meta_tune=pool["meta"][split:split + EXPECTED_COUNTS["meta_tune"]])
    flat = [seq for ids in members.values() for seq in ids]
    if (any(len(ids) != EXPECTED_COUNTS[r] for r, ids in members.items()) or len(flat) != len(set(flat))
            or members != protocol["memberships"] or members != store.protocol["memberships"]
            or any(list(store.ids(r)) != ids for r, ids in members.items())):
        raise ValueError("Meta/P2 memberships overlap or disagree with the frozen manifest")
    return protocol, gate


def _bases(store, roots, role, protocol, gate):
    if len(roots) != 2:
        raise ValueError("provide ordered Ridge X1 and GRU roots")
    lineages, evaluations, directories = [], [], []
    for family, root in zip(SPEC["base_order"], map(Path, roots)):
        lineage_path = root / "lineage.json"
        lineage_sha = file_hash(lineage_path)
        lineage = _read(lineage_path)
        if lineage_sha != protocol["base_lineage_sha256"][family] or lineage["schema"] != "research_meta_base_v1":
            raise ValueError("base lineage binding mismatch")
        if (lineage["family"] != family or lineage["stage"] != "P2" or lineage["seed"] != 17
                or lineage["fit_seq_ix"] != protocol["memberships"]["fit"]
                or lineage["tune_seq_ix"] != protocol["memberships"]["tune"]
                or lineage["stage_protocol_sha256"] != protocol["stage_protocol_sha256"]):
            raise ValueError("base Fit/Tune/family/seed/stage mismatch; in-sample Meta predictions forbidden")
        training = _read(_reference(lineage["fit_binding"]))
        choice = _read(_reference(lineage["selection"]))
        _reference(lineage["checkpoint"])
        if (any(training[key] != lineage[key] for key in ("stage", "family", "seed", "fit_seq_ix", "tune_seq_ix"))
                or training["protocol_sha256"] != protocol["stage_protocol_sha256"]
                or any(choice[key] != lineage[key] for key in ("stage", "family", "seed"))
                or choice["fit_binding_sha256"] != lineage["fit_binding"]["sha256"]
                or choice["checkpoint"] != lineage["checkpoint"] or choice["selection_role"] != "tune"
                or gate["base_selection_sha256"][family] != lineage["selection"]["sha256"]):
            raise ValueError("base training/selection/checkpoint provenance mismatch")
        if not _time(training["started_utc"]) <= _time(choice["locked_utc"]) <= _time(gate["opened_utc"]):
            raise ValueError("base selection must precede Meta opening")
        directory = root / role
        provenance = _read(directory / "provenance.json")
        metrics = _read(directory / "metrics.json")
        if (provenance["role"] != role or provenance["seq_ix"] != protocol["memberships"][role]
                or provenance["lineage_sha256"] != lineage_sha
                or provenance["selection_sha256"] != lineage["selection"]["sha256"]
                or provenance["checkpoint_sha256"] != lineage["checkpoint"]["sha256"]
                or provenance["predictions_sha256"] != metrics["predictions_sha256"]
                or provenance["moments_sha256"] != metrics["moments_sha256"]
                or _time(metrics["created_utc"]) < _time(gate["opened_utc"])
                or _time(provenance["created_utc"]) < _time(metrics["created_utc"])):
            raise ValueError("base prediction provenance mismatch")
        lineages.append({"family": family, "path": str(lineage_path.resolve()), "sha256": lineage_sha,
                         "selection_sha256": lineage["selection"]["sha256"], "checkpoint_sha256": lineage["checkpoint"]["sha256"]})
        evaluations.append({"provenance_path": str((directory / "provenance.json").resolve()),
                            "provenance_sha256": file_hash(directory / "provenance.json")})
        directories.append(directory)
    # Reuse the frozen exact dtype/order/SHA and per-sequence moment checker.
    bases = _Bases(directories, store.ids(role), role)
    return bases, lineages, evaluations


class ExplicitWeightedMoments(WeightedMoments):
    """Keep the proven centered solver, but NEVER call WeightedMoments.update.

    response may be a residual in [-4,4]; weights are supplied explicitly from
    original clipped targets and are not recomputed from the response.
    """
    def update(self, x, response, sample_weights, mask):
        x, response, weights, mask = map(np.asarray, (x, response, sample_weights, mask))
        if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != self.features or not np.isfinite(x).all():
            raise ValueError("finite float32 features required on every row")
        if response.shape != (len(x), 2) or weights.shape != response.shape:
            raise ValueError("response/weights must have shape [rows,2]")
        if mask.shape != (len(x),) or mask.dtype != np.bool_:
            raise ValueError("boolean scoring mask required")
        y, w = response[mask].astype(np.float64), weights[mask].astype(np.float64)
        if not np.isfinite(y).all() or not np.isfinite(w).all() or np.any(w < 0):
            raise ValueError("finite response and nonnegative original-target weights required")
        self.input_rows += len(x)
        self.rows += len(y)
        x = x[mask].astype(np.float64)
        self.sum_w += w.sum(axis=0)
        self.sum_wy += (w * y).sum(axis=0)
        self.sum_wyy += (w * y * y).sum(axis=0)
        self.sum_wx += x.T @ w
        self.sum_wxy += x.T @ (w * y)
        for target in range(2):
            self.sum_wxx[target] += x.T @ (x * w[:, target, None])


def meta_features(kind, x0, ridge, gru):
    if kind not in SPEC["recipes"]:
        raise ValueError("unknown meta recipe")
    x0, ridge, gru = map(np.asarray, (x0, ridge, gru))
    if (x0.dtype != np.float32 or x0.ndim != 2 or x0.shape[1] != 112
            or ridge.dtype != np.float32 or gru.dtype != np.float32
            or ridge.shape != (len(x0), 2) or gru.shape != ridge.shape
            or not all(np.isfinite(a).all() for a in (x0, ridge, gru))):
        raise ValueError("finite float32 raw112/base predictions required")
    r, g = np.clip(ridge, -2, 2), np.clip(gru, -2, 2)
    return np.concatenate((r, g) if kind == "C2-STACK" else (x0, g, r), axis=1)


def training_response(kind, y, gru, mask):
    y = np.asarray(y, np.float32)
    mask = np.asarray(mask)
    if (y.ndim != 2 or y.shape[1] != 2 or mask.shape != (len(y),) or mask.dtype != np.bool_
            or not np.isfinite(y[mask]).all()):
        raise ValueError("finite scored original targets and boolean mask required")
    clipped = np.clip(y, -2, 2)
    weights = np.abs(clipped)
    if kind == "C2-STACK":
        return clipped, weights
    if kind != "C3-RESIDUAL" or np.asarray(gru).shape != y.shape or not np.isfinite(gru).all():
        raise ValueError("invalid residual recipe/baseline")
    return clipped - np.clip(np.asarray(gru, np.float32), -2, 2), weights


def _sequences(store, role, bases):
    count = 0
    for number, (seq, x, y, mask) in enumerate(store.iter_sequences(role, "X0")):
        if number >= len(bases.ids) or seq != bases.ids[number] or len(x) != SEQUENCE_LENGTH:
            raise ValueError("whole-sequence iteration order/length mismatch")
        bases.check_sequence(number, y, mask)
        yield seq, x, y, mask, bases.predictions[0][number], bases.predictions[1][number]
        count += 1
    if count != len(bases.ids):
        raise ValueError("incomplete ordered membership")


@dataclass
class MetaModel:
    kind: str
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray
    directory: Path

    def __post_init__(self):
        if self.kind not in SPEC["recipes"]:
            raise ValueError("unsupported meta kind")
        dimension = SPEC["recipes"][self.kind]["features"]
        shapes = ((dimension,), (dimension,), (dimension, 2), (2,))
        for array, shape in zip((self.mean, self.scale, self.coefficients, self.intercept), shapes):
            if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError("invalid float32 meta model parameters")
        if np.any(self.scale <= 0):
            raise ValueError("positive scaler required")

    def predict_sequence(self, x0, ridge, gru):
        features = meta_features(self.kind, x0, ridge, gru)
        prediction = ((features - self.mean) / self.scale) @ self.coefficients + self.intercept
        if self.kind == "C3-RESIDUAL":
            prediction = np.clip(gru, -2, 2) + prediction
        if prediction.dtype != np.float32 or not np.isfinite(prediction).all():
            raise ValueError("invalid meta output")
        return prediction  # Canonical evaluator applies the final clip.


def fit_meta(store, base_predictions_dirs, output_dir, kind):
    """Two MetaFit passes: all-row scaler, then masked original-weight ridge.

    Requires the coordinator's frozen meta_protocol.json/meta_open.json first.
    Records SPEC/code/protocol/all base prediction SHA before requesting values.
    Never reads MetaTune/Compare. No data-dependent checkpoint or lambda choice.
    """
    protocol, gate = _stage(store, kind, "meta_fit")
    bases, lineages, evaluations = _bases(store, base_predictions_dirs, "meta_fit", protocol, gate)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    prefit = {"spec": SPEC, "kind": kind, "spec_sha256": canonical_hash(SPEC), "code_sha256": source_hashes(),
              "meta_protocol_sha256": file_hash(Path(store.root) / "meta_protocol.json"),
              "meta_open_sha256": file_hash(Path(store.root) / "meta_open.json"),
              "stage_protocol_sha256": protocol["stage_protocol_sha256"],
              "memberships": protocol["memberships"], "base_lineages": lineages,
              "base_evaluations": bases.provenance, "base_provenance": evaluations, "created_utc": utc_now(),
              "versions": versions(), "numpy_build": np.show_config(mode="dicts"),
              "thread_environment": {name: os.environ.get(name) for name in
                                     ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")},
              "thread_count_observed": False}
    write_json(output_dir / "binding.json", prefit, exclusive=True)
    wall, cpu = time.monotonic(), time.process_time()
    try:
        dimension = SPEC["recipes"][kind]["features"]
        scaler = PopulationMoments(dimension)
        for _, x, _, _, r, g in _sequences(store, "meta_fit", bases):
            scaler.update(meta_features(kind, x, r, g))
        mean, scale = scaler.scaler()
        with (output_dir / "scaler.npz").open("xb") as stream:
            np.savez(stream, mean=mean, scale=scale, count=np.int64(scaler.count))
        moments = ExplicitWeightedMoments(dimension)
        for _, x, y, mask, r, g in _sequences(store, "meta_fit", bases):
            features = (meta_features(kind, x, r, g) - mean) / scale
            response, weights = training_response(kind, y, g, mask)
            for offset in range(0, len(x), CHUNK_ROWS):
                rows = slice(offset, offset + CHUNK_ROWS)
                moments.update(features[rows], response[rows], weights[rows], mask[rows])
        with (output_dir / "moments.npz").open("xb") as stream:
            np.savez(stream, **moments.arrays())
        coefficients, intercept = moments.solve(SPEC["ridge_lambda"])
        model = MetaModel(kind, mean, scale, coefficients.astype(np.float32), intercept.astype(np.float32), output_dir.resolve())
        with (output_dir / "weights.npz").open("xb") as stream:
            np.savez(stream, coefficients=model.coefficients, intercept=model.intercept,
                     coefficients_float64=coefficients, intercept_float64=intercept)
        # Revalidate metadata without requesting any target/feature values.
        final_protocol, final_gate = _stage(store, kind, "meta_fit")
        final_bases, final_lineages, final_evaluations = _bases(store, base_predictions_dirs, "meta_fit", final_protocol, final_gate)
        if (source_hashes() != prefit["code_sha256"] or lineages != final_lineages or evaluations != final_evaluations
                or bases.provenance != final_bases.provenance or final_protocol != protocol or final_gate != gate):
            raise ValueError("Meta binding changed during fit")
        manifest = {"schema": "research_meta_model_v1", "status": "complete", "kind": kind,
                    "files": {name: file_hash(output_dir / name) for name in ("binding.json", "scaler.npz", "moments.npz", "weights.npz")},
                    "scaler_rows": scaler.count, "loss_rows": moments.rows, "weight_sum": moments.sum_w.tolist(),
                    "wall_seconds": time.monotonic() - wall, "process_cpu_seconds": time.process_time() - cpu}
        write_json(output_dir / "manifest.json", manifest, exclusive=True)
        write_json(output_dir / "selection.json", {"kind": kind, "manifest_sha256": file_hash(output_dir / "manifest.json"),
                   "rule": SPEC["selection"], "locked_utc": utc_now(), "MetaTune_read": False}, exclusive=True)
        return model
    except BaseException as exc:
        write_json(output_dir / "failure.json", {"type": type(exc).__name__, "error": str(exc), "utc": utc_now()}, exclusive=True)
        raise


def load_meta(output_dir):
    output_dir = Path(output_dir)
    manifest, binding = _read(output_dir / "manifest.json"), _read(output_dir / "binding.json")
    selection = _read(output_dir / "selection.json")
    if (manifest["schema"] != "research_meta_model_v1" or manifest["status"] != "complete"
            or selection["manifest_sha256"] != file_hash(output_dir / "manifest.json")
            or selection["kind"] != manifest["kind"] or binding["kind"] != manifest["kind"]
            or binding["spec"] != SPEC or binding["spec_sha256"] != canonical_hash(SPEC)
            or binding["code_sha256"] != source_hashes()):
        raise ValueError("meta model/spec/code/selection binding mismatch")
    for name in ("binding.json", "scaler.npz", "moments.npz", "weights.npz"):
        if file_hash(output_dir / name) != manifest["files"][name]:
            raise ValueError("meta artifact SHA mismatch")
    with np.load(output_dir / "scaler.npz", allow_pickle=False) as scaler, np.load(output_dir / "weights.npz", allow_pickle=False) as weights:
        return MetaModel(manifest["kind"], scaler["mean"], scaler["scale"], weights["coefficients"], weights["intercept"], output_dir.resolve())


def evaluate_meta(store, role, base_predictions_dirs, model_or_path, output_dir):
    """Evaluate MetaTune/authorized Compare with fixed bases, scaler and model."""
    if role not in ("meta_tune", "compare"):
        raise PermissionError("meta evaluation allows only MetaTune/authorized Compare")
    # Reload to prevent caller-mutated arrays escaping the immutable selection.
    model = load_meta(model_or_path.directory if isinstance(model_or_path, MetaModel) else model_or_path)
    protocol, gate = _stage(store, model.kind, role)
    bases, lineages, evaluations = _bases(store, base_predictions_dirs, role, protocol, gate)
    binding = _read(model.directory / "binding.json")
    if (binding["base_lineages"] != lineages or binding["memberships"] != protocol["memberships"]
            or binding["meta_protocol_sha256"] != file_hash(Path(store.root) / "meta_protocol.json")
            or binding["meta_open_sha256"] != file_hash(Path(store.root) / "meta_open.json")):
        raise ValueError("evaluation bases/stage differ from the Meta fit")
    if role == "compare":
        compare_gate = _read(Path(store.root) / "compare_open.json")
        if compare_gate["meta_selection_sha256"][model.kind] != file_hash(model.directory / "selection.json"):
            raise ValueError("Compare selection barrier mismatch")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "provenance.json", {"model_directory": str(model.directory), "role": role,
               "selection_sha256": file_hash(model.directory / "selection.json"), "base_lineages": lineages,
               "base_evaluations": bases.provenance, "base_provenance": evaluations,
               "seq_ix": bases.ids, "created_utc": utc_now()}, exclusive=True)

    class EvaluationView:
        current = None

        def ids(self, requested_role):
            if requested_role != role:
                raise ValueError("unexpected meta role")
            return bases.ids.copy()

        def iter_sequences(self, requested_role, representation):
            if requested_role != role or representation != "X0":
                raise ValueError("unexpected meta input view")
            for seq, x, y, mask, r, g in _sequences(store, role, bases):
                self.current = (seq, r, g)
                yield seq, x, y, mask  # Real X0; no seq_ix-as-feature substitution.
                if self.current is not None:
                    raise RuntimeError("unconsumed meta sequence")

        def predict(self, x):
            if self.current is None:
                raise RuntimeError("meta prediction outside sequence order")
            _, r, g = self.current
            self.current = None
            return model.predict_sequence(x, r, g)

    view = EvaluationView()
    return evaluate(view, role, view.predict, output_dir, "X0")
