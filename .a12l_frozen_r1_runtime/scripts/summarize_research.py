"""Audit saved development comparisons and paired, sequence-level uncertainty."""
from __future__ import annotations

import json
import argparse
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"
import lightgbm  # Same SYSTEM32 C++ runtime as the selected tree models.
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alpha_connectome.research import (
    EVIDENCE, ResearchStore, bootstrap_scores, evaluate, file_hash,
    paired_comparison, utc_now, write_json,
)
from alpha_connectome.research_blend import _Bases, blend_predictions, evaluate_blend


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_metrics(directory, ids, role="compare"):
    metrics = read_json(directory / "metrics.json")
    if metrics["role"] != role or metrics["sequence_count"] != len(ids):
        raise ValueError("comparison role or sequence count differs")
    for name, key in (("predictions.npy", "predictions_sha256"), ("moments.npz", "moments_sha256")):
        if file_hash(directory / name) != metrics[key]:
            raise ValueError("evaluation artifact changed")
    with np.load(directory / "moments.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["seq_ix"], ids)
        scores = bootstrap_scores(data["moments"], np.arange(len(ids))[None])[0]
        np.testing.assert_allclose(scores, [metrics["wp_t0"], metrics["wp_t1"]], atol=1e-13, rtol=0)
        if not np.isfinite(metrics["wp"]):
            raise ValueError("nonfinite aggregate WP")
        np.testing.assert_allclose(metrics["wp"], scores.mean(), atol=1e-13, rtol=0)
    return metrics


def summarize_p1():
    store = ResearchStore()
    ids = store.ids("compare")
    directories, results = {}, {}
    for stage in ("P1", "P1_extensions"):
        for path in sorted((EVIDENCE / stage / "selections").glob("*.json")):
            outer = read_json(path)
            selection = outer.get("selection", outer)
            for name, digest in outer["artifacts"].items():
                if file_hash(EVIDENCE / name) != digest:
                    raise ValueError("selected model artifact changed")
            directory = EVIDENCE / selection["attempt_dir"] / "compare"
            directories[path.stem] = directory
            results[path.stem] = {"selection_sha256": file_hash(path),
                                  "tune_wp": selection["choice"]["tune"]["wp"],
                                  "compare": check_metrics(directory, ids)}
    if len(results) != 13:
        raise ValueError("all thirteen P1 base comparisons are required")
    base_dirs = [directories["W1-R1"], directories["W1-GRU"]]
    for recipe in ("C0", "C1"):
        path = EVIDENCE / "blends/selections" / f"{recipe}.json"
        selection = read_json(path)
        for base in selection["base_selections"]:
            if file_hash(ROOT / base["selection_path"]) != base["selection_sha256"]:
                raise ValueError("blend base choice changed")
        directory = EVIDENCE / "blends" / recipe / "compare"
        if not (directory / "metrics.json").exists():
            evaluate_blend(store, "compare", base_dirs, selection["alpha"], directory)
        provenance = read_json(directory / "provenance.json")
        np.testing.assert_array_equal(np.asarray(selection["alpha"], np.float32), provenance["alpha"])
        directories[recipe] = directory
        results[recipe] = {"selection_sha256": file_hash(path), "alpha": selection["alpha"],
                           "tune_wp": selection["tune"]["wp"], "compare": check_metrics(directory, ids)}
    for recipe, result in results.items():
        for control in ("W1-GRU", "W1-R1"):
            result[f"delta_vs_{control}"] = result["compare"]["wp"] - results[control]["compare"]["wp"]
            result[f"paired_vs_{control}"] = paired_comparison(directories[recipe], directories[control])

    # Section 5.3 permits these development-only blend probes after Compare.
    exploratory = {}
    for recipe in sorted(set(results) - {"W1-GRU", "C0", "C1"}):
        directory = EVIDENCE / "P1/exploratory_blends" / recipe
        if recipe == "W1-R1":
            directory = directories["C0"]
        elif not (directory / "metrics.json").exists():
            bases = _Bases([directories[recipe], directories["W1-GRU"]], ids, "compare")
            number = 0
            def prediction(_):
                nonlocal number
                value = blend_predictions(bases.predictions[0][number], bases.predictions[1][number], [.5, .5])
                number += 1
                return value
            write_json(directory / "provenance.json", {
                "kind": "exploratory development blend chosen after Compare; not confirmation",
                "base_order": [recipe, "W1-GRU"], "alpha": [.5, .5],
                "base_artifacts": bases.provenance, "created_utc": utc_now()}, exclusive=True)
            evaluate(store, "compare", prediction, directory)
            if number != len(ids):
                raise ValueError("blend iteration count differs")
        score = check_metrics(directory, ids)
        exploratory[recipe] = {"compare": score,
                               "delta_vs_gru": score["wp"] - results["W1-GRU"]["compare"]["wp"],
                               "paired_vs_gru": paired_comparison(directory, directories["W1-GRU"])}
    # Preserve input fingerprints before the shared cache is eventually removed.
    write_json(EVIDENCE / "P1/compare_source_arrays.json", {str(i): store.raw_hash(i) for i in ids}, exclusive=True)
    summary = {"stage": "P1", "created_utc": utc_now(), "script_sha256": file_hash(__file__),
               "base_recipes": 13, "prelocked_blends": 2, "compare_sequences": len(ids),
               "results": results, "exploratory_equal_blends_with_gru": exploratory,
               "limitations": ["development comparisons, multiple testing", "one training seed",
                               "short neural duration, no convergence claim", "prior holdout use unknown"]}
    write_json(EVIDENCE / "P1/catalogue_summary.json", summary, exclusive=True)
    return [{"recipe": key, "wp": value["compare"]["wp"],
             "delta_vs_gru": value["delta_vs_W1-GRU"],
             "ci95_delta_vs_ridge": value["paired_vs_W1-R1"]["ci95_delta_mean"]}
            for key, value in sorted(results.items(), key=lambda item: -item[1]["compare"]["wp"])]


def summarize_p2():
    # The coordinator freezes these exact output locations before opening Compare.
    from research_followup import StageStore
    from alpha_connectome.research_stages import validate_gate
    root = EVIDENCE / "P2"
    gate = read_json(root / "compare_open.json")
    validate_gate(root, "compare", gate)
    plan = read_json(root / "evaluation_plan.json")
    entries = plan["report_entries"]
    if len(entries) != 16 or not {"P2-GRU-S17", "P2-R1"}.issubset(entries):
        raise ValueError("P2 expects nine bases, four blends, two Meta models and Q-PREFIX4")
    ids = StageStore("P2").ids("compare")
    directories, results = {}, {}
    for recipe_id, entry in entries.items():
        selection = EVIDENCE / entry["selection"]
        digest = file_hash(selection)
        base_digest = gate["selection_sha256"].get(recipe_id)
        extra_digest = plan["additional_locks"].get(entry["selection"])
        if digest not in (base_digest, extra_digest):
            raise ValueError("summary selection is not bound by the Compare gate")
        directory = EVIDENCE / entry["evaluation_dir"]
        directories[recipe_id] = directory
        results[recipe_id] = {"selection_sha256": digest,
                              "compare": check_metrics(directory, ids)}
    for recipe_id, result in results.items():
        for control in ("P2-GRU-S17", "P2-R1"):
            result[f"delta_vs_{control}"] = result["compare"]["wp"] - results[control]["compare"]["wp"]
            result[f"paired_vs_{control}"] = paired_comparison(directories[recipe_id], directories[control])
    summary = {"stage": "P2", "created_utc": utc_now(), "script_sha256": file_hash(__file__),
               "evaluation_plan_sha256": file_hash(root / "evaluation_plan.json"),
               "compare_sequences": len(ids), "results": results,
               "limitations": ["development selection; multiple comparisons", "partially reused P1 Compare",
                               "one training seed", "prior holdout use unknown"]}
    write_json(root / "catalogue_summary.json", summary, exclusive=True)
    return [{"recipe": key, "wp": value["compare"]["wp"],
             "delta_vs_gru": value["delta_vs_P2-GRU-S17"],
             "ci95_delta_vs_ridge": value["paired_vs_P2-R1"]["ci95_delta_mean"]}
            for key, value in sorted(results.items(), key=lambda item: -item[1]["compare"]["wp"])]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("P1", "P2"), default="P1")
    args = parser.parse_args()
    print(json.dumps(summarize_p1() if args.stage == "P1" else summarize_p2(),
                     indent=2, ensure_ascii=False), flush=True)
