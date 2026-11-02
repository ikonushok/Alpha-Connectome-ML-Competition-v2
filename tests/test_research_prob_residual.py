import numpy as np

from alpha_connectome import research_prob_residual as prob
from alpha_connectome.research import file_hash


def test_probability_features_replace_only_one_hot_columns():
    raw = np.arange(2240, dtype=np.float32).reshape(20, 112)
    gate_probabilities = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    g = np.linspace(-3, 3, 40, dtype=np.float32).reshape(20, 2)
    e = np.linspace(3, -3, 40, dtype=np.float32).reshape(20, 2)
    values = prob.probability_residual_features(
        raw, gate_probabilities, g, e, warmup_steps=3)
    np.testing.assert_array_equal(values[:, :112], raw)
    np.testing.assert_array_equal(values[:3, 112:116], 0)
    np.testing.assert_array_equal(
        values[3:, 112:116], np.broadcast_to(gate_probabilities, (17, 4)))
    np.testing.assert_array_equal(values[:, 116:118], np.clip(g, -2, 2))
    np.testing.assert_array_equal(values[:3, 118:120], 0)
    np.testing.assert_array_equal(values[3:, 118:120], np.clip(e[3:], -2, 2))


def test_probability_features_reject_temperature_or_nonprobabilities():
    raw = np.zeros((5, 112), np.float32)
    base = np.zeros((5, 2), np.float32)
    for invalid in (np.array([.2, .2, .2, .2], np.float32),
                    np.array([-.1, .2, .3, .6], np.float32)):
        try:
            prob.probability_residual_features(raw, invalid, base, base, warmup_steps=1)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid frozen probabilities accepted")


def test_no_e_view_changes_only_last_two_columns():
    class View:
        ids = (1,)
        weight_mean = np.ones(2, np.float32)

        def get(self, _seq):
            x = np.arange(240, dtype=np.float32).reshape(2, 120)
            return x, np.ones((2, 2), np.float32), np.array([False, True])

    original = View().get(1)[0]
    changed = prob.NoEView(View()).get(1)[0]
    np.testing.assert_array_equal(changed[:, :118], original[:, :118])
    np.testing.assert_array_equal(changed[:, 118:120], 0)


def test_recipe_is_exact_prob_r_std_and_u512_binding():
    config = prob._config()
    prob._validate_recipe(config)
    assert config["probabilities"]["temperature"] == 1.0
    assert config["probabilities"]["confidence_transform"] == "none"
    assert config["residual"]["initialization"] == "unchanged standard ResidualGRU"
    inspected = prob.inspect_protocol()
    comparison = inspected["comparison"]
    assert comparison["membership_sha256"] == prob.U512_MEMBERSHIP_SHA256
    assert comparison["fit_meta_overlap"] == []
    assert set(comparison["ordered_seq_ix"]).isdisjoint(inspected["memberships"]["base"])
    assert set(comparison["ordered_seq_ix"]).isdisjoint(inspected["memberships"]["meta"])


def test_meta_gate_is_prespecified():
    config = {"meta": {"gate_mean_delta": .0005, "gate_target_delta_floor": -.001}}
    control = {"wp_t0": .4, "wp_t1": .4, "wp": .4}
    candidate = {"wp_t0": .3991, "wp_t1": .4021, "wp": .4006}
    assert prob._meta_gate(candidate, control, config)["status"] == "pass"
    candidate["wp_t0"] = .3989
    assert prob._meta_gate(candidate, control, config)["status"] == "fail"


def test_probability_meta_view_gate_reads_only_prefix(tmp_path):
    class Reader:
        def __init__(self, tail):
            self.tail = tail

        def __call__(self, _seq):
            raw = np.zeros((20_000, 112), np.float32)
            raw[:99] = np.float32(0.25)
            raw[99:] = self.tail
            targets = np.zeros((20_000, 2), np.float32)
            mask = np.arange(20_000) >= 99
            return raw, targets, mask

    class Gate:
        def probabilities_from_statistics(self, statistics):
            assert statistics.shape == (224,)
            return np.array([.1, .2, .3, .4], np.float64)

    prediction = tmp_path / "0.npz"
    with prediction.open("xb") as stream:
        np.savez(stream, seq_ix=np.int64(7), route=np.int64(3),
                 global_prediction=np.zeros((20_000, 2), np.float32),
                 specialist=np.ones((20_000, 2), np.float32))
    prob.write_json(tmp_path / "manifest.json", {
        "seq_ix": [7], "files_sha256": {"0.npz": file_hash(prediction)}})
    scaler = (np.zeros(112, np.float32), np.ones(112, np.float32))
    first = prob.ProbabilityMetaView(Reader(np.float32(10)), scaler, tmp_path,
                                     [7], [7], Gate()).get(7)[0]
    second = prob.ProbabilityMetaView(Reader(np.float32(-10)), scaler, tmp_path,
                                      [7], [7], Gate()).get(7)[0]
    np.testing.assert_array_equal(first[:, 112:116], second[:, 112:116])
    np.testing.assert_array_equal(first[99:, 112:116],
                                  np.broadcast_to(np.array([.1, .2, .3, .4], np.float32),
                                                  (19_901, 4)))
