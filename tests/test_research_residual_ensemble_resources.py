from alpha_connectome.research_residual_ensemble_resources import (
    ResidualEnsembleCpuPool, _active_reservations,
)


def test_active_reservations_counts_only_open_declared_leases():
    state = {"leases": {"a": {"closed": False, "cpu_threads": 4, "ram_limit": 10},
                        "b": {"closed": True, "cpu_threads": 8, "ram_limit": 20}},
             "events": [{"cpu_threads": 99}]}
    assert _active_reservations(state) == [(4, 10)]


def test_preflight_reports_foreign_and_requested_reservations(tmp_path):
    root = tmp_path
    policy = root / "configs/policy.json"
    registries = [root / f"registry{i}" for i in range(4)]
    for directory in registries:
        directory.mkdir(parents=True)
    (registries[0] / "state.json").write_text(
        '{"leases":{"x":{"closed":false,"cpu_threads":2,"ram_limit":1024}}}', encoding="utf-8")
    policy.parent.mkdir()
    policy.write_text(__import__("json").dumps({
        "schema": "residual_ensemble_cpu_bridge_v1",
        "registry_directory": "registry-own",
        "limits": {"common_cpu_threads": 16, "common_reserved_ram_bytes": 48 * 1024**3,
                   "minimum_available_ram_bytes": 8 * 1024**3,
                   "minimum_free_disk_bytes": 32 * 1024**3, "lock_timeout_seconds": 1},
        "inputs": {name: f"registry{i}" for i, name in enumerate(
            ("v1_registry", "v2_registry", "catboost_registry", "a02_registry"))},
        "worker": {"id": "residual_ensemble", "cpu_threads": 4,
                   "max_ram_bytes": 8 * 1024**3, "max_disk_bytes": 10 * 1024**3,
                   "output_directory": "output", "allowed_stages": ["meta_replay"]},
        "contracts": {"no_scientific_timeouts": True,
                      "bounded_units_hold_all_admission_locks": True,
                      "never_evict_other_workers": True},
    }), encoding="utf-8")
    snapshot = lambda: {"host_visibility_confirmed": True,
                        "ram_available_bytes": 64 * 1024**3,
                        "disk_free_bytes": 100 * 1024**3}
    pool = ResidualEnsembleCpuPool(policy, snapshot=snapshot)
    pool._foreign = lambda: [(2, 1024)]
    result = pool.preflight()
    assert result["status"] == "admissible"
    assert result["foreign_reservations"] == {"count": 1, "cpu_threads": 2, "ram_bytes": 1024}
    assert result["requested"]["cpu_threads"] == 4
