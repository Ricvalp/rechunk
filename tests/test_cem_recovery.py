"""Two identical seeded elite actions collapsed the four-round CEM pilot."""

from types import SimpleNamespace
import torch
from rechunk.teachers.optimization import optimize


class TiedObjective:
    def __init__(self):
        self.cfg = {
            "optimizer": "cem",
            "B": 2,
            "L_f": 0,
            "edit_radius": 0.625,
            "population": 10,
            "iterations": 4,
            "elite_fraction": 0.2,
            "initial_std_fraction": 0.5,
        }
        self.ds = SimpleNamespace(task="single_route")
        self.expert = torch.zeros(1, 2, 2)
        self.model = torch.nn.Identity().eval()
        self.transitions = 0

    def __call__(self, u):
        self.transitions += len(u) * 2
        return {"J": torch.ones(len(u))}


def test_tied_objective_explores_after_one_expert_seed():
    _, work = optimize(TiedObjective(), 17)
    for iteration in work["trace"]:
        assert iteration["seeded_candidates"] == 1
        assert iteration["elite_cost_tie"]
        assert iteration["variance_recovery_coordinates"] == 4
        assert iteration["mean_std"] == 0.3125
    _, old = optimize(TiedObjective(), 17, legacy_cem=True)
    assert old["trace"][0]["seeded_candidates"] == 2
    assert old["trace"][0]["mean_std"] < 1.1e-5
