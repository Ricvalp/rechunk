"""Independent native state restoration, decision clocks, exposure and physical audits."""

import numpy as np
import pytest

from rechunk.artifacts import serial
from rechunk.geometric.data import prepare
from rechunk.geometric.evaluation import (
    Branch,
    _advance,
    _audit_one,
    _hold,
    _outcome,
    _prefix,
    _replay_prefix,
    _verification,
)


class FixedChunk:
    cfg = {"H": 16, "K": 4, "M": 1}

    def __init__(self, value):
        self.value = np.array(value, dtype=float)
        self.inputs = []

    def sample(self, h, seed):
        self.inputs.append(h.copy())
        values = np.tile(self.value, (16, 1))
        return values, values


def test_pendulum_cadence_clipping_and_physical_history(tmp_path):
    data = prepare("pendulum_recovery", tmp_path)
    eid = data.split["validation"][0]
    run = Branch(data, eid, 1)
    p = FixedChunk([-7.8])
    _advance(run, p, ("test",), pulse=4, bias_vec=np.array([-0.5]), pulse_len=4, until=12)
    assert [c["t"] for c in run.calls] == [1, 4, 8]
    np.testing.assert_allclose(p.inputs[0][:3], data.history(eid, 1))
    np.testing.assert_allclose(data.norm.decode_action(p.inputs[2][2:3]), [-8])
    assert np.argmax(run.flags) + run.t0 == 4 and sum(run.flags) == 4
    np.testing.assert_array_equal(np.array(run.applied)[3:7], np.full((4, 1), -8))
    score = _outcome(run, 1, 4, -0.5, 4, False, False)
    assert (score["exposure"], score["pulse_end"], score["remaining_budget"]) == (
        "full",
        8,
        72,
    )
    assert score["nonzero_applied_differences"] == 4


def test_hold_only_after_pulse_and_basin_exit_overrides_previous_hold():
    poses = np.zeros((22, 1))
    vel = np.zeros_like(poses)
    # A previous hold, followed by a sole post-pulse entry and six good observations.
    poses[14:16] = 0.15
    early = _hold(poses, vel, range(22), 13, False)
    assert not early["success"] and early["recovery_steps"] is None and early["first_entry"] == 13
    at_start = _hold(poses, vel, range(22), 0, False)
    assert at_start["success"] and at_start["confirmed_hold_step"] == 9
    assert not _hold(poses, vel, range(22), 0, True)["success"]


@pytest.mark.parametrize("task", ["pendulum_recovery", "pusht"])
def test_disposable_physical_audit_and_identical_query(tmp_path, task):
    data = prepare(task, tmp_path)
    eid = data.split["validation"][0]
    t, b, k, lf = 4, 8, 4, 2
    q = t + k
    ep = data.episode(eid)
    v = _verification(data, eid, t, {})
    if task == "pusht":
        assert v["source_a_verified"] and v["render_rng_equal"]
    p = FixedChunk(ep.actions[t])
    tr = serial(_prefix(data, eid, t, p, ("prefix",), np.zeros(data.action_dim), 4, v))
    branch = Branch(data, eid, t, verification=v)
    try:
        _replay_prefix(branch, tr)
        assert np.allclose(branch.velocity(), tr["velocities"][-1], atol=1e-10)
        corrupt = {**tr, "query_history": np.add(0.1, tr["query_history"]).tolist()}
    finally:
        branch.close()
    branch = Branch(data, eid, t, verification=v)
    try:
        with pytest.raises(ValueError, match="replay differs"):
            _replay_prefix(branch, corrupt)
    finally:
        branch.close()
    path = np.array([data.history(eid, i) for i in range(q, q + b + lf + 1)])
    r = dict(
        episode_id=eid,
        t=t,
        q=q,
        B=b,
        K=k,
        H=16,
        L_f=lf,
        method="fixture",
        applied_prefix=ep.actions[t:q],
        expert_block=ep.actions[q : q + b],
        candidate_actions=ep.actions[q : q + b],
        predicted_path=path,
        unchanged_path=path,
        candidate_id="paired",
        accepted=False,
    )
    m, tr = _audit_one(
        data, r, v, True, [(dict(model_kind="none", condition="demo"), p)], {"K": 4}, 17
    )
    assert m["physical_available"] and m["branches"]["teacher"]["completed_follow"]
    np.testing.assert_array_equal(
        tr["branches"]["unchanged"]["poses"], tr["branches"]["teacher"]["poses"]
    )
    assert np.max(np.abs(np.asarray(tr["expert"]) - tr["branches"]["teacher"]["poses"])) < 1e-4
    assert m["branches"]["teacher"]["endpoint_rms"] < 1e-5
    assert m["branches"]["teacher"]["predicted_endpoint_rms"] == 0.0
    if task == "pusht":
        assert m["complete_contact_window"] and m["contact_observations"] == b + 1
        assert m["measured_contact_transitions"] == sum(
            x != y
            for x, y in zip(
                tr["branches"]["unchanged"]["contacts"][:b],
                tr["branches"]["unchanged"]["contacts"][1 : b + 1],
            )
        )
        assert m["rotated_5deg"] == (m["measured_angle_range_deg"] >= 5)
    assert "student:none:demo" in tr["branches"]
    assert [x["t"] for x in tr["branches"]["student:none:demo"]["calls"]] == [
        q,
        q + 4,
        q + 8,
    ]
    assert np.max(m["branches"]["teacher"]["endpoint_absolute_velocity_error"]) == 0.0
    m2, _ = _audit_one(
        data, {**r, "method": "ccil_block_disturbed_action"}, v, False, [], {"K": 4}, 17
    )
    assert not m2["physical_available"]
