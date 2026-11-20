"""Plan first, print concrete caps, then run each eligible shard in topological order."""

import argparse
from pathlib import Path

from rechunk.planning import make_plan
from rechunk.runner import Run

p = argparse.ArgumentParser()
p.add_argument("--profile", required=True)
p.add_argument("--config", type=Path)
p.add_argument("--root", type=Path, default=Path("artifacts"))
p.add_argument("--task")
a = p.parse_args()
manifest, plan = make_plan(a.config or Path("configs/experiments") / (a.profile + ".yaml"), a.root)
print(
    f"{manifest}: {len(plan['jobs'])} jobs. Estimated {plan['estimated']}. Caps {plan['config']['caps']}",
    flush=True,
)
run = Run(manifest)
for jid, j in run.jobs.items():
    if not a.task or j["task"] == a.task:
        run.run(jid)
