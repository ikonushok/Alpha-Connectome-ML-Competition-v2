"""Prepare a deterministic pilot membership manifest; never fit or write files.

check uses only repository JSON/TOML. prepare reads the external train footer;
--read-seq-ix additionally permits the code path reading that service column.
The flag is not user authorization: obtain explicit permission before execution.
The prepared JSON is printed to stdout for review and explicit persistence.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import platform
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DEFAULT_MANIFEST = ROOT / "configs" / "pilot_wave1_split.json"


def canonical_hash(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def ranked(ids: list[int], seed: int, namespace: str) -> list[int]:
    def key(seq_ix: int) -> tuple[str, int]:
        message = f"{namespace}\n{seed}\n{seq_ix}\n".encode("ascii")
        return hashlib.sha256(message).hexdigest(), seq_ix

    return sorted(ids, key=key)


def validate_manifest(manifest: dict) -> None:
    if manifest["schema"] != "pilot_wave1_split_v1":
        raise ValueError("Unknown manifest schema")
    if manifest["algorithm"] != "sha256_rank_v1":
        raise ValueError("Unknown ranking algorithm")
    if type(manifest["seed"]) is not int:
        raise ValueError("Seed must be an integer")
    if manifest["frozen"] or manifest["run_permission"]:
        raise ValueError("This preparatory tool cannot approve freeze or fit")
    roles = manifest["pool_order"]
    if len(roles) != len(set(roles)) or set(roles) != set(manifest["pool_counts"]):
        raise ValueError("Pool names must be unique and complete")
    if any(type(count) is not int or count <= 0 for count in manifest["pool_counts"].values()):
        raise ValueError("Pool counts must be positive integers")
    if sum(manifest["pool_counts"].values()) != manifest["parent_base_count"]:
        raise ValueError("Pool counts do not match the proposed Base")
    for role, count in manifest["active_counts"].items():
        if not 0 < count <= manifest["pool_counts"][role]:
            raise ValueError(f"Invalid active prefix: {role}")
    for stage in ("P2", "P3"):
        for role, count in manifest["future_views"][stage].items():
            if not 0 < count <= manifest["pool_counts"][role]:
                raise ValueError(f"Invalid future prefix: {stage}/{role}")
    if manifest["stratification"]["mode"] != "none":
        raise ValueError("This tool has no scale labels and cannot stratify")
    if manifest["status"] == "planned_waiting_for_seq_ix":
        if manifest["base_seq_ix"] or any(manifest["pool_seq_ix"].values()):
            raise ValueError("A planned template cannot contain partial membership")
        if any(manifest["active_seq_ix"].values()):
            raise ValueError("A planned template cannot contain active IDs")
        return
    if manifest["status"] != "materialized_not_frozen":
        raise ValueError("Unknown manifest status")
    observed = manifest["source"]["observed"]
    if not isinstance(observed, dict):
        raise ValueError("Materialized membership needs source evidence")
    if observed["row_groups"] != manifest["source"]["expected_row_groups"]:
        raise ValueError("Source row-group count differs")
    if observed["rows"] != manifest["source"]["expected_rows"]:
        raise ValueError("Source row count differs")
    if observed["feature_or_target_values_read"] or observed["valid_or_valid_mask_opened"]:
        raise ValueError("Source inspection exceeded the narrow preparation scope")
    if manifest["unassigned_train_count"] != observed["row_groups"] - manifest["parent_base_count"]:
        raise ValueError("Unassigned count differs from the source census")
    base = manifest["base_seq_ix"]
    if len(base) != manifest["parent_base_count"] or len(set(base)) != len(base):
        raise ValueError("Base membership is incomplete or duplicated")
    all_ids = []
    for role in roles:
        ids = manifest["pool_seq_ix"][role]
        if len(ids) != manifest["pool_counts"][role]:
            raise ValueError(f"Wrong pool cardinality: {role}")
        if any(type(item) is not int for item in ids):
            raise ValueError("seq_ix must be integer keys, not row-group indices")
        all_ids.extend(ids)
    if len(set(all_ids)) != len(all_ids) or set(all_ids) != set(base):
        raise ValueError("Pools overlap or differ from Base")
    for role, count in manifest["active_counts"].items():
        if manifest["active_seq_ix"][role] != manifest["pool_seq_ix"][role][:count]:
            raise ValueError(f"Active membership is not the ordered prefix: {role}")
    if manifest["membership_sha256"] != canonical_hash(manifest["pool_seq_ix"]):
        raise ValueError("Pool membership checksum differs")
    if manifest["active_membership_sha256"] != canonical_hash(manifest["active_seq_ix"]):
        raise ValueError("Active membership checksum differs")
    payload = {key: value for key, value in manifest.items() if key != "payload_sha256"}
    if manifest["payload_sha256"] != canonical_hash(payload):
        raise ValueError("Manifest payload checksum differs")


def materialize(template: dict, census: list[list[int]], observed: dict) -> dict:
    result = deepcopy(template)
    # Re-preparation always computes from the source census, never old pool IDs.
    ids = [pair[0] for pair in census]
    groups = [pair[1] for pair in census]
    if any(type(item) is not int for item in ids):
        raise ValueError("Census seq_ix must be integers")
    if len(set(ids)) != len(ids) or groups != list(range(len(census))):
        raise ValueError("Census needs unique IDs and complete row-group order")
    if len(ids) != result["source"]["expected_row_groups"]:
        raise ValueError("Census cardinality differs from the data contract")
    seed = result["seed"]
    base = ranked(ids, seed, result["base_namespace"])[:result["parent_base_count"]]
    assigned = ranked(base, seed, result["roles_namespace"])
    result["base_seq_ix"] = base
    cursor = 0
    for role in result["pool_order"]:
        count = result["pool_counts"][role]
        subset = assigned[cursor:cursor + count]
        result["pool_seq_ix"][role] = ranked(
            subset, seed, result["pool_order_namespace_prefix"] + role
        )
        cursor += count
    result["active_seq_ix"] = {
        role: result["pool_seq_ix"][role][:count]
        for role, count in result["active_counts"].items()
    }
    result["source"]["observed"] = observed
    result["source"]["observed"]["census_sha256"] = canonical_hash(census)
    result["unassigned_train_count"] = len(ids) - len(base)
    result["status"] = "materialized_not_frozen"
    result["recipe_sha256"] = hashlib.sha256(
        (ROOT / result["recipe_config"]).read_bytes()
    ).hexdigest()
    result["generator_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["membership_sha256"] = canonical_hash(result["pool_seq_ix"])
    result["active_membership_sha256"] = canonical_hash(result["active_seq_ix"])
    result["payload_sha256"] = canonical_hash(
        {key: value for key, value in result.items() if key != "payload_sha256"}
    )
    validate_manifest(result)
    return result


def inspect_source(template: dict, read_seq_ix: bool) -> tuple[list[list[int]], dict]:
    # Lazy imports: check and pure membership validation need only the stdlib.
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from alpha_connectome.data import footer_sha256, validate_schema
    from alpha_connectome.paths import load_data_paths

    source = template["source"]
    path = load_data_paths(ROOT / source["path_config"]).train
    before = path.stat()
    census = []
    column_read_groups = 0
    with pq.ParquetFile(path) as parquet:
        validate_schema(parquet.schema_arrow, "train")
        metadata = parquet.metadata
        if metadata.num_row_groups != source["expected_row_groups"]:
            raise ValueError("Unexpected number of train row groups")
        if metadata.num_rows != source["expected_rows"]:
            raise ValueError("Unexpected number of train rows")
        column = parquet.schema_arrow.get_field_index("seq_ix")
        for group_index in range(metadata.num_row_groups):
            group = metadata.row_group(group_index)
            if group.num_rows != source["sequence_length"]:
                raise ValueError(f"Unexpected row-group length: {group_index}")
            stats = group.column(column).statistics
            if stats is not None and stats.has_min_max and stats.null_count == 0:
                if stats.min != stats.max:
                    raise ValueError(f"Multiple seq_ix in row group: {group_index}")
                seq_ix = int(stats.min)
            elif read_seq_ix:
                # Never request feature, target, step or mask columns.
                column_values = parquet.read_row_group(
                    group_index, columns=["seq_ix"], use_threads=False
                )["seq_ix"]
                if column_values.null_count:
                    raise ValueError(f"Null seq_ix in row group: {group_index}")
                values = column_values.to_numpy()
                if len(values) != source["sequence_length"] or np.any(values != values[0]):
                    raise ValueError(f"Invalid sequence membership: {group_index}")
                seq_ix = int(values[0])
                column_read_groups += 1
            else:
                raise ValueError(
                    f"seq_ix footer statistics absent at group {group_index}; "
                    "data pages not read. Separate permission is required for --read-seq-ix."
                )
            census.append([seq_ix, group_index])
    footer_hash = footer_sha256(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Train changed during inspection")
    observed = {
        "bytes": before.st_size,
        "mtime_ns": before.st_mtime_ns,
        "row_groups": len(census),
        "rows": source["expected_rows"],
        "footer_sha256": footer_hash,
        "seq_ix_column_groups_read": column_read_groups,
        "feature_or_target_values_read": False,
        "valid_or_valid_mask_opened": False,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pyarrow_version": pa.__version__,
    }
    return census, observed


def check_protocol(manifest: dict) -> dict:
    validate_manifest(manifest)
    config_path = ROOT / manifest["recipe_config"]
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    names = ["W1-R0", "W1-R1", "W1-LGB", "W1-MLP", "W1-GRU", "W1-TCN"]
    if config["protocol"]["recipe_order"] != names or set(config["recipes"]) != set(names):
        raise ValueError("The first wave must contain exactly the six specified recipes")
    if config["protocol"]["run_permission"] or config["protocol"]["budget_policy"] != "open_by_user_request":
        raise ValueError("Unexpected authority/budget policy")
    if config["protocol"]["seed"] != manifest["seed"]:
        raise ValueError("Protocol and split seeds differ")
    if config["neural_common"]["checkpoint_epochs"] != [1, 3]:
        raise ValueError("Unexpected first-wave checkpoints")
    if config["features"]["X1"]["dimension"] != 4 * 112:
        raise ValueError("X1 dimension does not match its four blocks")
    tcn = config["recipes"]["W1-TCN"]
    field = 1 + tcn["convolutions_per_block"] * (tcn["kernel_size"] - 1) * sum(tcn["dilations"])
    if field != tcn["receptive_field"]:
        raise ValueError("TCN receptive field differs from its architecture")
    if manifest["recipe_sha256"] is not None:
        if hashlib.sha256(config_path.read_bytes()).hexdigest() != manifest["recipe_sha256"]:
            raise ValueError("Recipes changed after split binding")
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != manifest["generator_sha256"]:
            raise ValueError("Split generator changed after binding")
    return {
        "status": "structure_ok",
        "manifest_status": manifest["status"],
        "recipes": names,
        "active_counts": manifest["active_counts"],
        "parent_base_count": manifest["parent_base_count"],
        "active_membership_sha256": manifest["active_membership_sha256"],
        "fit_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "prepare"])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--read-seq-ix", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    check_protocol(manifest)
    if args.command == "check":
        if args.read_seq_ix:
            parser.error("--read-seq-ix is only for an explicitly authorized prepare")
        result = check_protocol(manifest)
    else:
        census, observed = inspect_source(manifest, args.read_seq_ix)
        result = materialize(manifest, census, observed)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
