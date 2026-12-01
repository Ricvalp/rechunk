"""One-update integration check of pilot selection, paper testing and focused parent reuse."""

import argparse
from pathlib import Path

import yaml

from rechunk.artifacts import file_hash, read, write_json
from rechunk.geometric.__main__ import validate
from rechunk.geometric.pipeline import run_graph
from rechunk.geometric.protocol import REPO, config_at, freeze, plan


def verify(task, root, output):
    output.mkdir(exist_ok=True, parents=True)
    pilot = output / "pilot"
    paper = output / "paper"
    results = {}
    for study in ("pilot", "paper", "geodesic"):
        run = output / study
        c = config_at(REPO / f"configs/geometric/{task}_{study}.yaml")
        # Reduced budgets for an integration check; all numerical/acceptance tolerances are preserved.
        c.update(
            models=["neural"],
            families=["fm"],
            seeds=[17],
            wm_width=8,
            policy_width=8,
            policy_batch=4,
            wm_batch=4,
            wm_steps=1,
            fm_steps=1,
            dp_steps=1,
            M=1,
            train_proposals=2,
            screen_cases=1,
            audit_cases=1,
            geodesic_cases=1,
            eval_episode_limit=2 if study == "pilot" else 40,
            eval_phases=[4],
            eval_biases=[0.0, 0.5],
            eval_resets=1,
            matched_cases=11 if task == "pusht" else 1,
            mesh_intervals=[2, 4, 8],
        )
        c["solver"].update(
            max_steps=2, max_direct=1, max_corrector=1, ccil_max_iter=1, geodesic_max_iter=1
        )
        cfg = output / f"{study}.yaml"
        with cfg.open("w") as f:
            yaml.safe_dump(c, f)
        planned = plan(
            cfg,
            root,
            run,
            "cpu",
            selection=pilot / "selection.json" if study != "pilot" else None,
            parent=paper if study == "geodesic" else None,
        )
        if study == "pilot":
            run_graph(run, "screen", True)
            selection = freeze(run)
            selection_hash = file_hash(pilot / "selection.json")
        else:
            assert freeze(run) == selection
        run_graph(run, "report", True)
        sd = run / "seeds/17"
        ev = read(sd / "evaluate/evaluation.json")
        assert ev["split"] == ("validation" if study == "pilot" else "test")
        assert file_hash(pilot / "selection.json") == selection_hash
        if study == "geodesic":
            assert planned["model_fits"] == planned["proposer_fits"] == 0
            for stage, key in (("fit", "models"), ("fit", "proposers"), ("labels", "banks")):
                child = read(sd / stage / "index.json")[key]
                parent = read(paper / "seeds/17" / stage / "index.json")[key]
                assert [v["hash"] for v in child] == [v["hash"] for v in parent]
        results[study] = dict(
            scope=c["scope"],
            evaluation_split=ev["split"],
            rollouts=len(ev["rollouts"]),
            audits=len(ev["audits"]),
            selection=selection["status"],
            B=selection["B"],
            student_conditions=[
                (r["condition"], r["status"])
                for r in read(sd / "students/index.json")["conditions"]
            ],
            verified=validate(run),
        )
        write_json(output / "verified.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["pendulum", "pusht"], required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify(args.task, args.root.resolve(), args.out.resolve())
