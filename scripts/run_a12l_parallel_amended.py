"""Run frozen A12L with the explicitly authorized parallel resource amendment."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
AMENDMENT = ROOT / "configs/experiment_lgb_specialists_v1.a12l.r1.parallel_amendment.json"
sys.path.insert(0, str(SRC))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_amendment() -> dict:
    amendment = json.loads(AMENDMENT.read_text(encoding="utf-8"))
    expected_limits = {
        "max_workers": 2,
        "max_gpu_workers": 2,
        "max_cpu_threads": 20,
        "max_vram_bytes": 12 * 2**30,
        "minimum_free_vram_bytes": 2 * 2**30,
    }
    if (
        amendment.get("schema") != "lgb_specialists_a12l_parallel_amendment_v1"
        or amendment.get("status") != "authorized"
        or amendment.get("base_policy_sha256")
        != "bd802f9e23af725ab514774053bc30666883560ad52696af29b40ff337fa7e01"
        or amendment.get("derived_limits") != expected_limits
        or amendment.get("worker_overrides")
        != {
            "worker_id": "lgb_a11",
            "max_ram_bytes": 16 * 2**30,
            "max_disk_bytes": 32 * 2**30,
        }
        or amendment.get("allowed_stages") != [
            "A12L_oof", "A12L_final", "A12L_native", "A12L_benchmark",
        ]
        or amendment.get("stage_overrides") != {
            "A12L_native": {
                "max_ram_bytes": 4 * 2**30,
                "max_disk_bytes": 6 * 2**30,
            }
        }
        or amendment.get("constraints", {}).get("do_not_stop_or_signal_existing_processes")
        is not True
    ):
        raise PermissionError("invalid A12L parallel resource amendment")
    freeze = ROOT / amendment["scientific_freeze"]["path"]
    if _sha256(freeze) != amendment["scientific_freeze"]["sha256"]:
        raise PermissionError("A12L scientific freeze changed")
    return amendment


def _install_frozen_x1(amendment: dict) -> Path:
    binding = amendment["frozen_runtime_source"]
    snapshot = ROOT / binding["snapshot_path"]
    if _sha256(snapshot) != binding["sha256"]:
        raise PermissionError("frozen X1 runtime snapshot changed")
    logical = ROOT / binding["logical_path"]
    name = "alpha_connectome.research_x1_specialists"
    module = types.ModuleType(name)
    module.__file__ = str(logical)
    module.__package__ = "alpha_connectome"
    module.__spec__ = importlib.util.spec_from_loader(name, loader=None, origin=str(logical))
    sys.modules[name] = module
    source = snapshot.read_bytes()
    exec(compile(source, str(logical), "exec"), module.__dict__)
    return logical.resolve()


def _publish_dynamic_control(experiment, result: dict, lease) -> dict:
    """Publish the two user-approved rows against the current unique U512 control."""
    if (
        result.get("status") != "complete"
        or result.get("recipe") != "A12L"
        or result.get("membership_sha256")
        != "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
    ):
        raise ValueError("complete exact U512 A12L result required")
    result_path = experiment.EVIDENCE / "A12L/benchmark/result.json"
    approved_result_sha256 = "4cb4885bba38884566e5cbe757feb540729cee0a0690416097ff0e687d2f1234"
    if experiment.file_hash(result_path) != approved_result_sha256:
        raise ValueError("A12L result differs from the user-approved evidence")
    approved = {
        "A12L": {
            "wp_t0": 0.39934396770490804,
            "wp_t1": 0.4108281820402869,
            "wp": 0.4050860748725975,
            "ci": [-0.022737741064597403, -0.011140325579525852],
        },
        "A12L-NOE": {
            "wp_t0": 0.3907438744277704,
            "wp_t1": 0.40821935454113517,
            "wp": 0.3994816144844528,
            "ci": [-0.028679764939877485, -0.01596333355748731],
        },
    }
    from alpha_connectome.research_x1_specialists import _format_number, _parse_published_mean

    labels = {
        "A12L": "A12L: G LightGBM + E из A11L",
        "A12L-NOE": "A12L-NOE: G LightGBM без специалистов",
    }
    document = ROOT / "docs/model_results.md"
    with lease.pool.document_lock("model_results"):
        text = document.read_text(encoding="utf-8")
        header = ("| Модель / рецепт | Этап · выборка | WP t0 | WP t1 | "
                  "Средний WP | Δ к контролю | Submissions | Итог |")
        if text.count(header) != 1:
            raise ValueError("model_results must retain one canonical table")
        lines = text.splitlines()
        controls = [line for line in lines if "**0,000000**" in line]
        if (len(controls) != 1
                or "A16-ENS: A14 + A11L-LIN" not in controls[0]
                or _parse_published_mean(controls[0]) != 0.429949):
            raise ValueError("the user-approved A16-ENS control changed")
        displayed_control_mean = 0.429949
        replacements = []
        for name, label in labels.items():
            metric = result["metrics"][name]
            ci = result["paired_bootstrap"][name]["ci95_delta_mean"]
            if ({key: metric[key] for key in ("wp_t0", "wp_t1", "wp")}
                    != {key: approved[name][key] for key in ("wp_t0", "wp_t1", "wp")}
                    or ci != approved[name]["ci"]):
                raise ValueError("metrics or CI differ from the user-approved result")
            displayed_mean = float(f"{metric['wp']:.6f}")
            delta = displayed_mean - displayed_control_mean
            expected_delta = {"A12L": -0.024863, "A12L-NOE": -0.030467}[name]
            if float(f"{delta:.6f}") != expected_delta:
                raise ValueError("displayed delta differs from the user-approved row")
            link = ("../artifacts/runs/lgb_specialists_a11l_a12l_20261103/"
                    f"A12L/benchmark/variants/{name}/metrics.json")
            replacement = (
                f"| [{label}]({link}) | U512 | {_format_number(metric['wp_t0'])} | "
                f"{_format_number(metric['wp_t1'])} | **{_format_number(metric['wp'])}** | "
                f"**{_format_number(delta)}** |  | Сопоставимый development-результат; "
                "Δ к A16-ENS по отображаемому mean; paired 95% CI Δ к frozen A14-ENS "
                f"[{_format_number(ci[0])}; {_format_number(ci[1])}] |"
            )
            replacements.append((name, label, displayed_mean, replacement))
        separator = "|---|---|---:|---:|---:|---:|---|---|"
        planned_rows = {
            name: [line for line in lines if line.startswith(f"| {label} |")] 
            for name, label in labels.items()
        }
        published_rows = {
            name: [line for line in lines if line.startswith(f"| [{label}](")]
            for name, label in labels.items()
        }
        pristine = all(len(planned_rows[name]) == 1
                       and "U512 · план" in planned_rows[name][0]
                       and not published_rows[name] for name in labels)
        already_published = all(not planned_rows[name]
                                and published_rows[name] == [replacement]
                                for name, _, _, replacement in replacements)
        if pristine:
            for name in labels:
                lines.remove(planned_rows[name][0])
            for _, _, displayed_mean, replacement in replacements:
                insert_index = lines.index(separator) + 1
                while insert_index < len(lines):
                    row = lines[insert_index]
                    if not row.startswith("|") or "U512 · план" in row:
                        break
                    if _parse_published_mean(row) < displayed_mean:
                        break
                    insert_index += 1
                lines.insert(insert_index, replacement)
        elif not already_published:
            raise ValueError("A12L rows are neither pristine nor exactly published")
        rendered = "\n".join(lines) + "\n"
        if pristine:
            temporary = document.with_suffix(".md.a12l.tmp")
            temporary.write_text(rendered, encoding="utf-8", newline="\n")
            os.replace(temporary, document)
    publication = {
        "status": "published",
        "recipe": "A12L",
        "result_sha256": approved_result_sha256,
        "model_results_sha256": experiment.file_hash(document),
        "rows": list(labels.values()),
        "current_control": {
            "recipe": "A16-ENS: A14 + A11L-LIN",
            "displayed_mean": displayed_control_mean,
        },
        "frozen_scoring_control": "A14-ENS: BLEND-RAW",
        "delta_rebased_under_dynamic_control_rule": True,
    }
    publication_path = experiment.EVIDENCE / "A12L/benchmark/publication.json"
    if publication_path.exists():
        if experiment._read_json(publication_path) != publication:
            raise ValueError("existing A12L publication marker differs")
    else:
        experiment.write_json(publication_path, publication, exclusive=True)
    return publication


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="A12L_oof", choices=(
        "A12L_oof", "A12L_final", "A12L_native", "A12L_benchmark",
    ))
    parser.add_argument(
        "--preview-u512",
        action="store_true",
        help="run exact U512 scoring but do not publish or write the benchmark stage marker",
    )
    parser.add_argument(
        "--publish-u512",
        action="store_true",
        help="publish the previously previewed user-approved rows and complete the stage",
    )
    args = parser.parse_args(argv)
    if args.preview_u512 and args.publish_u512:
        parser.error("preview and publish are mutually exclusive")
    if args.preview_u512 or args.publish_u512:
        args.stage = "A12L_benchmark"
    amendment = _load_amendment()
    if args.stage not in amendment["allowed_stages"]:
        raise PermissionError("stage outside the authorized A12L amendment")
    logical_x1 = _install_frozen_x1(amendment)

    from alpha_connectome import research_lgb_specialists as experiment

    disk_file_hash = experiment.file_hash
    frozen_x1_sha256 = amendment["frozen_runtime_source"]["sha256"]

    def runtime_file_hash(path):
        if Path(path).resolve() == logical_x1:
            return frozen_x1_sha256
        return disk_file_hash(path)

    base_apply_a12_activation = experiment._apply_a12_activation

    def parallel_apply_a12_activation(pool, profile):
        pool = base_apply_a12_activation(pool, profile)
        if pool.policy_sha256 != amendment["base_policy_sha256"]:
            raise PermissionError("base worker policy identity changed")
        derived = deepcopy(pool.policy)
        derived["limits"].update(amendment["derived_limits"])
        if args.stage != "A12L_benchmark":
            derived["workers"]["lgb_a11"]["max_disk_bytes"] = amendment[
                "worker_overrides"
            ]["max_disk_bytes"]
            derived["workers"]["lgb_a11"]["max_ram_bytes"] = amendment[
                "worker_overrides"
            ]["max_ram_bytes"]
        if args.stage in amendment["stage_overrides"]:
            derived["workers"]["lgb_a11"].update(
                amendment["stage_overrides"][args.stage]
            )
        pool.policy = derived
        pool._validate()
        return pool

    experiment.file_hash = runtime_file_hash
    experiment._apply_a12_activation = parallel_apply_a12_activation
    if args.preview_u512:
        candidate = experiment.require_execution_gates(args.stage)
        with experiment.acquire_stage(args.stage) as lease:
            result = experiment._run_u512(candidate, lease, recipe="A12L")
    elif args.publish_u512:
        completed = experiment._completed_stage("A12L_benchmark")
        if completed is not None:
            if (completed.get("recipe") != "A12L"
                    or completed.get("publication") != "published"):
                raise ValueError("existing A12L benchmark marker differs")
            result = completed
        else:
            candidate = experiment.require_execution_gates(args.stage)
            with experiment.acquire_stage(args.stage) as lease:
                result = experiment._run_u512(candidate, lease, recipe="A12L")
                publication = _publish_dynamic_control(experiment, result, lease)
                result = experiment._write_stage_marker(
                    "A12L_benchmark",
                    (
                        experiment.EVIDENCE / "A12L/benchmark/result.json",
                        experiment.EVIDENCE / "A12L/benchmark/publication.json",
                    ),
                    recipe="A12L",
                    benchmark_variants=list(experiment.BENCHMARK_VARIANTS["A12L"]),
                    publication=publication["status"],
                    health=lease.health_snapshot(),
                )
    else:
        result = experiment.run_stage(args.stage)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
