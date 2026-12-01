"""Family-correct supervision, immutable labels and exact resumability."""

import numpy as np
import pytest
import torch

from rechunk.artifacts import read
from rechunk.geometric.data import prepare
from rechunk.geometric.policies import fit_policy, load_policy
from rechunk.policies.network import TemporalUNet, alpha_schedule, sample_normalized, train_loss
from rechunk.policies.records import NoAcceptedLabels


class Constant(torch.nn.Module):
    def forward(self, t, x, h, cache, mask):
        return torch.zeros_like(x) + 0.3


@pytest.mark.parametrize("family", ["fm", "dp"])
@pytest.mark.parametrize("d", [1, 2])
def test_family_objective_and_sampler(family, d):
    torch.set_num_threads(1)
    cfg = dict(family=family, revision=False, diffusion_steps=20, method="irrelevant-augmentation")
    h = torch.zeros(2, 3)
    y = torch.arange(16 * d * 2).reshape(2, 16, d).float() / 50
    seed = 776
    rng = torch.Generator().manual_seed(seed)
    actual = train_loss(Constant(), cfg, h, None, None, y, rng)
    rng.manual_seed(seed)
    eps = torch.randn(y.shape, generator=rng)
    if family == "fm":
        residual = y - eps
    else:
        t = torch.randint(1, 21, (2,), generator=rng)
        a = alpha_schedule(20, "cpu")[t, None, None]
        residual = a.sqrt() * eps - (1 - a).sqrt() * y
    assert torch.allclose(actual, torch.mean((residual - 0.3) ** 2))
    net = TemporalUNet(3, 8, d, revision=False)
    assert net.high.first[0].in_channels == d and net.out.out_channels == d
    x = sample_normalized(Constant(), cfg, h, torch.ones_like(eps), torch.ones(2, 16, 1), eps, 4)
    if family == "fm":
        assert torch.allclose(x, eps + 0.3, atol=1e-6)
    else:
        a = alpha_schedule(20, "cpu")
        check = eps
        for t, prev in zip((20, 15, 10, 5), (15, 10, 5, 0)):
            # An independent angular form of the deterministic v-prediction DDIM step.
            delta = torch.acos(a[t].sqrt()) - torch.acos(a[prev].sqrt())
            check = check * torch.cos(delta) - 0.3 * torch.sin(delta)
        assert torch.allclose(check, x, atol=2e-6)


@pytest.mark.parametrize("family", ["fm", "dp"])
def test_mixed_policy_fit_and_resume(tmp_path, family):
    torch.set_num_threads(1)
    data = prepare("pendulum_recovery", tmp_path / "original")
    cfg = dict(
        H=16,
        K=4,
        M=2,
        fm_steps=4,
        dp_steps=4,
        policy_batch=5,
        policy_width=8,
        synthetic_fraction=0.25,
    )
    eid = data.split["train"][0]
    ep = data.episode(eid)
    label = dict(
        id="fixture",
        episode_id=eid,
        history=data.history(eid, 4),
        target=ep.actions[4:20],
        model_kind="fixture",
        proposer_family="fm",
        augmentation="continuation",
        source_kind="model_generated_training_target",
        model_hash="a" * 64,
        proposer_hash="b" * 64,
        source_split="train",
        data_ids=data.ids,
    )
    with pytest.raises(NoAcceptedLabels):
        fit_policy(data, family, cfg, 30, tmp_path / "bad", "cpu", labels=[])
    with pytest.raises(ValueError):
        fit_policy(
            data,
            family,
            cfg,
            30,
            tmp_path / "bad",
            "cpu",
            labels=[{**label, "source_split": "test"}],
        )
    for foreign in (
        {"proposer_family": "dp"},
        {"augmentation": "one_shot"},
        {"model_hash": "c" * 64},
        {"proposer_hash": "0" * 64},
        {"proposer_hash": "invalid"},
    ):
        with pytest.raises(ValueError, match="parent|teachers"):
            fit_policy(
                data,
                family,
                cfg,
                30,
                tmp_path / "bad",
                "cpu",
                labels=[label, {**label, **foreign, "id": "second"}],
            )
    demo = fit_policy(data, family, cfg, 30, tmp_path / "demo", "cpu")
    full = fit_policy(data, family, cfg, 30, tmp_path / "full", "cpu", labels=[label])
    fit_policy(data, family, cfg, 30, tmp_path / "part", "cpu", labels=[label], stop_after=2)
    with pytest.raises(ValueError):
        fit_policy(
            data, family, {**cfg, "policy_batch": 3}, 30, tmp_path / "part", "cpu", labels=[label]
        )
    resumed = fit_policy(data, family, cfg, 30, tmp_path / "part", "cpu", labels=[label])
    p = load_policy(data, resumed, "cpu")
    a, b = p.sample(data.history(eid, 1), 728)
    assert a.shape == b.shape == (16, 1) and np.array_equal(data.project(a), b)
    assert np.array_equal(
        b, load_policy(data, full, "cpu").sample(data.policy_history(eid, 1), 728)[1]
    )
    ma, mb, md = [read(x.parent / "manifest.json") for x in (full, resumed, demo)]
    # Both ordinary student families fit the identical FM-authored labels under
    # their own generative loss and inference schedule.
    assert p.cfg["family"] == family and p.manifest["label_source"] == {
        "proposer_family": "fm",
        "augmentation": "continuation",
        "model_kind": "fixture",
        "model_hash": "a" * 64,
        "proposer_hash": "b" * 64,
    }
    assert md["label_source"] is None
    assert ma["initialization_hash"] == mb["initialization_hash"] == md["initialization_hash"]
    assert ma["order_digest"] == mb["order_digest"] and mb["unique_labels_seen"] == 1
    assert (mb["original_targets"], mb["synthetic_targets"]) == (15, 5)
    assert (md["original_targets"], md["synthetic_targets"]) == (20, 0)
    ra, rb = [torch.load(x.parent / "resume.pt", weights_only=True) for x in (full, resumed)]
    for k in ("net", "ema"):
        assert all(torch.equal(v, rb[k][n]) for n, v in ra[k].items())
    for i, states in ra["optimizer"]["state"].items():
        assert all(torch.equal(v, rb["optimizer"]["state"][i][n]) for n, v in states.items())
