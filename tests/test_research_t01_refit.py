from alpha_connectome import research_t01_refit as task


def test_clean_refit_split_is_deterministic_and_disjoint():
    split = task.derive_split()
    roles = split["memberships"]
    assert len(roles["fit8485"]) == 8485
    assert len(roles["fit8192"]) == 8192
    assert set(roles["fit8192"]) <= set(roles["fit8485"])
    for role in ("selection122", "evaluation146", "u512"):
        assert not set(roles["fit8485"]) & set(roles[role])
    assert split["checks"]["unused_count"] == 1342


def test_recipe_has_all_original_mg14_leaves_and_no_run_permission(tmp_path, monkeypatch):
    split = task.derive_split()
    monkeypatch.setattr(task, "SPLIT_OUTPUT", task.T01_MEMBERSHIPS)
    frozen = task.recipe(split)
    assert len(frozen["components"]) == 8
    assert frozen["status"] == "FROZEN_AWAITING_RUN_PERMISSION"
    assert frozen["implementation"]["coordinator_sha256"] == task.sha(task.RUNNER_IMPLEMENTATION)
    assert frozen["permissions"]["fit"] is False
    assert frozen["comparison_binding"]["u512_membership_sha256"] == task._read(task.U512)["membership_sha256"]
