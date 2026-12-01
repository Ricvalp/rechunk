"""Cross-stage checks on actual pendulum episodes and deterministic controlled perturbations."""

from pathlib import Path

import numpy as np
import pytest
import torch

from rechunk.artifacts import digest, read, write_json
from rechunk.geometric.banks import Case, Support, calibrate, ccil_draw, make_bank, unchanged
from rechunk.geometric.data import prepare
from rechunk.geometric.models import HistoryMap
from rechunk.geometric.protocol import (
    checked,
    config_at,
    footprint,
    freeze,
    plan,
    signed,
    stagepath,
)


class FixedPolicy:
    def __init__(self, value=0):
        self.value = value

    def sample(self, history, seed):
        assert len(history) == 6 and list(history[-3:]) == [1, 1, 1]
        chunk = np.full((16, 1), self.value)
        return chunk, chunk


def test_separate_presampled_banks_and_support(tmp_path):
    data = prepare("pendulum_recovery", tmp_path)
    c = config_at(Path("configs/geometric/pendulum_smoke.yaml"))
    opts = (10, "validation", 8, c)
    a = make_bank(data, FixedPolicy(), "fm", *opts, "a")
    b = make_bank(data, FixedPolicy(1), "dp", *opts, "b")
    assert a == make_bank(data, FixedPolicy(), "fm", *opts, "a")
    assert [r["episode_id"] for r in a] == [r["episode_id"] for r in b]
    assert len({r["episode_id"] for r in a}) == len(a)
    for x, y in zip(a, b, strict=True):
        assert x["t"] == y["t"] and x["q"] == x["t"] + 4
        orig = data.episode(x["episode_id"]).actions
        np.testing.assert_array_equal(x["expert_prefix"], orig[x["t"] : x["q"]])
        d1, d2 = [ccil_draw(data, r, 8, 0.05) for r in (x, y)]
        assert d1["id"] == d2["id"] and x["id"] != y["id"] != d2["id"]
        assert d1["normalized"] == d2["normalized"]
        ue = orig[x["q"] : x["q"] + 8]
        assert d1["normalized"][-1] == data.norm.action(ue)[-1].tolist()
        assert np.any(np.asarray(d1["normalized"][:-1]) != data.norm.action(ue)[:-1])
    support = Support(data, c)
    assert (
        support.record["training_pairs"] == 40 * 79
        and support.record["validation_pairs"] == 10 * 79
    )


@pytest.mark.parametrize("B", [8, 16])
def test_splice_uses_actual_query_and_preserves_every_suffix_command(tmp_path, B, monkeypatch):
    data = prepare("pendulum_recovery", tmp_path)
    c = config_at(Path("configs/geometric/pendulum_smoke.yaml"))
    c["solver"].update(endpoint_atol=1e-13, endpoint_rtol=1e-14)
    bank = make_bank(data, FixedPolicy(), "fm", 17, "train", 1, c, "fixture")[0]
    e = data.episode(bank["episode_id"])
    bank["t"], bank["q"] = 8, 12
    bank["history"] = data.history(bank["episode_id"], 8)
    bank["expert_prefix"] = e.actions[8:12]
    bank["applied_prefix"] = bank["expert_prefix"] + 0.01
    model = HistoryMap(data, "oracle", 1).double().eval()
    support = Support(data, c)
    cal = calibrate(data, model, c, B, support)
    case = Case(data, model, bank, B, c, "oracle", cal, support, "privileged_analytic_fixture")
    result = case.attempt("direct")
    assert result["accepted"], result["reasons"]
    target = np.asarray(result["label"]["target"])
    assert target.shape == (16, 1)
    np.testing.assert_allclose(target[B:], e.actions[12 + B : 28], rtol=0, atol=0)
    control = unchanged(case, result)
    assert (
        control["id"] == result["id"] and control["label"]["history"] == result["label"]["history"]
    )
    np.testing.assert_array_equal(control["label"]["target"], e.actions[12:28])
    assert control["endpoint_norm"] > result["endpoint_norm"]
    baseline = Case(
        data,
        model,
        {**bank, "applied_prefix": bank["expert_prefix"]},
        B,
        c,
        "oracle",
        cal,
        support,
        "fixture",
    )
    zero = baseline.attempt("direct")
    assert not zero["accepted"] and zero["already_adequate"] and zero["label"] is None
    invalid = Case(
        data, model, {**bank, "applied_prefix": None}, B, c, "oracle", cal, support, "fixture"
    )
    assert invalid.attempt("continuation")["native_reliable"]

    # A biased frozen surrogate still has an exact model anchor. Recorded reliability fails independently.
    def biased(h, u):
        delta = torch.tensor([0.0, 0.20, 0.0], dtype=h.dtype)
        return model(h, u) + delta

    def forbidden(*args, **kwargs):
        raise AssertionError("learned-only labeling called a physical plant")

    monkeypatch.setattr("rechunk.geometric.data.pendulum_step", forbidden)
    learned = Case(data, biased, bank, B, c, "neural", cal, support, "biased_fixture")
    np.testing.assert_allclose(
        learned.p.roll(learned.p.he, learned.p.ue), learned.p.y, rtol=0, atol=0
    )
    failed = learned.attempt("direct")
    assert not failed["accepted"] and "native_replay" in failed["reasons"]
    assert (
        failed["expert_replay"]["endpoint_rms"] > 0
        and failed["privilege"] == "learned_original_train"
    )


def test_hash_bound_horizon_selection_keeps_denominators(tmp_path):
    data = prepare("pusht", tmp_path)
    for name, expected, fractions in (
        ("passing", 8, [0.09, 0.1, 0.7, 0.5]),
        ("empty", None, [0, 0, 0, 0]),
    ):
        run = tmp_path / name
        p = plan("configs/geometric/pusht_smoke.yaml", data.root, run, "cpu")
        fit = stagepath(run, 17, "fit")
        f = signed({"parents": {"plan": p["checksum"]}, "files": {}})
        write_json(fit / "receipt.json", f)
        directory = stagepath(run, 17, "screen")
        rows = [
            dict(
                family="fm",
                method="continuation",
                model_kind="neural",
                radius=25,
                B=b,
                coverage=v,
                reliable_fraction=0.9,
                count=100,
            )
            for b, v in zip([4, 8, 12, 16], fractions, strict=True)
        ]
        write_json(
            directory / "index.json", dict(panels=rows + [dict(rows[0], radius=50, coverage=1.0)])
        )
        write_json(
            directory / "receipt.json",
            signed(
                dict(
                    parents=dict(plan=p["checksum"], fit=f["checksum"]), files=footprint(directory)
                )
            ),
        )
        selection = freeze(run)
        assert selection["B"] == expected and len(selection["panels"]) == 4
        assert digest(selection) == digest(freeze(run))
        payload = read(directory / "index.json")
        payload["panels"][0]["coverage"] = 1
        write_json(directory / "index.json", payload)
        with pytest.raises(ValueError, match="evidence"):
            freeze(run)


def test_paired_row_receipt_signs_new_body(tmp_path):
    parent = signed(dict(id="example", method="continuation"))
    derived = signed({**parent, "method": "unchanged_at_continuation"})
    assert derived["checksum"] != parent["checksum"]
    path = write_json(tmp_path / "paired.json", derived)
    assert checked(path) == derived


def test_missing_original_data_never_materializes_an_experiment(tmp_path):
    cfg = Path("configs/geometric/pendulum_smoke.yaml")
    run = tmp_path / "run"
    with pytest.raises(FileNotFoundError):
        plan(cfg, tmp_path, run, "cpu")
    assert not run.exists()
    prepare("pendulum_recovery", tmp_path)
    (tmp_path / "data/pendulum_recovery/actions.npy").unlink()
    with pytest.raises(FileNotFoundError):
        plan(cfg, tmp_path, run, "cpu")
    assert not run.exists()
